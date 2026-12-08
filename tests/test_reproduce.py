from __future__ import annotations

import argparse
import ast
import contextlib
import json
import socket
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from bench import run
from bench.host_state import runtime_state_errors
from bench.reproduce import __main__ as reproduce
from bench.reproduce import host_profile, pictologics_only, stages
from scripts import launch_benchmark
from scripts.launch_benchmark import _load_host_profile, build_commands

ROOT = Path(__file__).resolve().parents[1]


class HostProfileTests(unittest.TestCase):
    def test_generated_profile_passes_the_launcher_rules_without_the_hostname(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "host_profile.json"
            host_profile.write_host_profile(path, "linux-test-cpu-ab12")
            loaded = _load_host_profile(path)
            text = path.read_text(encoding="utf-8")
        self.assertEqual(loaded["payload"]["machine_id"], "linux-test-cpu-ab12")
        self.assertNotIn(socket.gethostname(), text)

    def test_a_profile_is_never_rewritten_for_another_machine(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "host_profile.json"
            host_profile.write_host_profile(path, "machine-a")
            with self.assertRaisesRegex(ValueError, "belongs to machine"):
                host_profile.write_host_profile(path, "machine-b")

    def test_suggested_ids_are_valid_and_not_the_hostname(self) -> None:
        suggested = host_profile.suggested_machine_id()
        self.assertRegex(suggested, r"^[a-z0-9][a-z0-9-]{0,63}$")
        self.assertNotIn(socket.gethostname().lower(), suggested)

    def test_pmset_tells_whether_a_mac_has_a_low_power_setting(self) -> None:
        for stdout, expected in (
            ("AC Power:\n Sleep On Power Button 1\n lowpowermode 0\n", True),
            ("Battery Power:\n powermode 1\nAC Power:\n powermode 0\n", True),
            # As on the macOS virtual machines of GitHub.
            ("AC Power:\n Sleep On Power Button 1\n sleep 0\n", False),
        ):
            with mock.patch.object(
                host_profile.subprocess,
                "run",
                return_value=SimpleNamespace(returncode=0, stdout=stdout),
            ):
                self.assertIs(host_profile.mac_has_low_power_setting(), expected)
        for failure in (
            {"return_value": SimpleNamespace(returncode=1, stdout="")},
            {"side_effect": OSError("no pmset")},
        ):
            with mock.patch.object(host_profile.subprocess, "run", **failure):
                self.assertIsNone(host_profile.mac_has_low_power_setting())

    def test_a_mac_without_a_low_power_setting_is_not_asked_for_one(self) -> None:
        # It cannot turn the setting on, as Linux without power profiles.
        for system, has_setting, required in (
            ("Darwin", False, None),
            ("Darwin", True, 0),
            ("Darwin", None, 0),  # pmset failed: the check stays.
            ("Linux", False, 0),
        ):
            with (
                mock.patch.object(host_profile.platform, "system", return_value=system),
                mock.patch.object(
                    host_profile, "mac_has_low_power_setting", return_value=has_setting
                ),
                mock.patch.object(host_profile, "can_prevent_sleep", return_value=True),
            ):
                state = host_profile.required_runtime_state()
            self.assertEqual(state["low_power_mode"], required, (system, has_setting))
            self.assertEqual(state["power_source"], "AC Power")
            self.assertIs(state["sleep_assertion_during_calculation"], True)

    def test_the_runs_skip_only_the_check_that_the_profile_leaves_out(self) -> None:
        # The launcher and the controller compare the power state with the
        # profile through runtime_state_errors.
        with (
            tempfile.TemporaryDirectory() as temporary,
            mock.patch.object(host_profile.platform, "system", return_value="Darwin"),
            mock.patch.object(
                host_profile, "mac_has_low_power_setting", return_value=False
            ),
            mock.patch.object(host_profile, "cpu_model", return_value="Apple M1"),
        ):
            path = Path(temporary) / "host_profile.json"
            host_profile.write_host_profile(path, "macos-apple-m1-ab12")
            payload = _load_host_profile(path)["payload"]
        required = payload["required_runtime_state"]
        self.assertIsNone(required["low_power_mode"])
        self.assertIn("pmset lists no low-power setting", " ".join(payload["notes"]))
        observed = {
            "power_source": "AC Power",
            "low_power_mode": None,
            "sleep_assertion": True,
        }
        self.assertEqual(
            runtime_state_errors(required, observed, require_sleep_assertion=True), []
        )
        battery = {**observed, "power_source": "Battery Power"}
        (error,) = runtime_state_errors(required, battery, require_sleep_assertion=True)
        self.assertIn("power source must be 'AC Power'", error)


class SettingsAndMarkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.settings = Path(self.temporary.name) / "settings.json"
        patcher = mock.patch.object(reproduce, "SETTINGS", self.settings)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.temporary.cleanup)

    def arguments(
        self,
        *,
        quick: bool = False,
        screens: bool = False,
        pictologics_only: bool = False,
    ):
        return argparse.Namespace(
            yes=True,
            result_root=self.temporary.name,
            machine_id=None,
            quick=quick,
            screens=screens,
            pictologics_only=pictologics_only,
        )

    def test_a_second_run_with_another_mode_is_refused(self) -> None:
        reproduce._settings(self.arguments(quick=True))
        self.assertTrue(json.loads(self.settings.read_text())["quick"])
        with self.assertRaisesRegex(stages.StageError, "already runs with screens"):
            reproduce._settings(self.arguments(screens=True))

    def test_a_started_full_run_never_switches_to_pictologics_only(self) -> None:
        settings = reproduce._settings(self.arguments())
        self.assertFalse(json.loads(self.settings.read_text())["pictologics_only"])
        machine_root = Path(settings["result_root"]) / settings["machine_id"]
        machine_root.mkdir(parents=True)
        (machine_root / stages.RUN_KIND_FILE).write_text('{"run_kind": "full"}')
        with self.assertRaisesRegex(
            stages.StageError, "already runs with pictologics_only = False"
        ):
            reproduce._settings(self.arguments(pictologics_only=True))

    def test_a_full_run_that_never_started_can_switch(self) -> None:
        # For example, the full run stopped at its compiler check.
        full = self.arguments()
        full.result_root = None
        solo = self.arguments(pictologics_only=True)
        solo.result_root = None
        with mock.patch.object(Path, "home", return_value=Path(self.temporary.name)):
            reproduce._settings(full)
            switched = reproduce._settings(solo)
        self.assertTrue(switched["pictologics_only"])
        self.assertEqual(Path(switched["result_root"]).name, "pictologics-only-results")
        self.assertTrue(json.loads(self.settings.read_text())["pictologics_only"])

    def test_a_named_result_folder_stays_when_switching(self) -> None:
        # The full run's command, which named the default folder, with the
        # option added.
        with mock.patch.object(Path, "home", return_value=Path(self.temporary.name)):
            full = self.arguments()
            full.result_root = str(reproduce._default_result_root(False))
            solo = self.arguments(pictologics_only=True)
            solo.result_root = full.result_root
            first = reproduce._settings(full)
            switched = reproduce._settings(solo)
        self.assertTrue(switched["pictologics_only"])
        self.assertEqual(switched["result_root"], first["result_root"])
        self.assertTrue(json.loads(self.settings.read_text())["pictologics_only"])

    def test_a_refused_switch_saves_nothing(self) -> None:
        full = self.arguments()
        full.result_root = None
        solo = self.arguments(pictologics_only=True)
        solo.result_root = None
        solo.machine_id = "another-machine"
        with mock.patch.object(Path, "home", return_value=Path(self.temporary.name)):
            reproduce._settings(full)
            before = self.settings.read_text()
            with self.assertRaisesRegex(stages.StageError, "machine_id"):
                reproduce._settings(solo)
        self.assertEqual(self.settings.read_text(), before)

    def test_a_pictologics_only_run_suggests_its_own_result_folder(self) -> None:
        arguments = self.arguments(pictologics_only=True)
        arguments.result_root = None
        with mock.patch.object(Path, "home", return_value=Path(self.temporary.name)):
            settings = reproduce._settings(arguments)
        self.assertEqual(Path(settings["result_root"]).name, "pictologics-only-results")

    def test_a_pictologics_only_folder_keeps_its_mode(self) -> None:
        reproduce._settings(self.arguments(pictologics_only=True))
        # The resume command may leave out the option.
        self.assertTrue(reproduce._settings(self.arguments())["pictologics_only"])

    def test_settings_from_before_the_option_belong_to_a_full_run(self) -> None:
        self.settings.write_text(
            json.dumps(
                {
                    "result_root": str(Path(self.temporary.name).resolve()),
                    "machine_id": "machine",
                    "quick": False,
                    "screens": False,
                    "first_start": {},
                }
            ),
            encoding="utf-8",
        )
        self.assertFalse(reproduce._settings(self.arguments())["pictologics_only"])
        # Its run has started: the machine folder holds its host profile.
        machine_root = Path(self.temporary.name) / "machine"
        machine_root.mkdir()
        (machine_root / "host_profile.json").write_text("{}")
        with self.assertRaises(stages.StageError):
            reproduce._settings(self.arguments(pictologics_only=True))

    def test_the_screens_are_refused_with_pictologics_only(self) -> None:
        with self.assertRaises(SystemExit):
            reproduce.main(["--pictologics-only", "--screens", "--status"])

    def test_markers_are_bound_to_the_release_lock_and_the_mode(self) -> None:
        context = stages.Context(
            result_root=Path(self.temporary.name),
            machine_id="machine",
            quick=False,
            screens=False,
            yes=True,
        )
        markers = stages.Markers(context)
        markers.mark("inputs")
        self.assertTrue(stages.Markers(context).done("inputs"))
        context.quick = True
        self.assertFalse(stages.Markers(context).done("inputs"))

    def test_a_stage_that_does_not_finish_its_work_runs_again(self) -> None:
        calls = []
        drawn = stages.Stage(
            "figures", "Draw", lambda c: calls.append("figures") or False, True
        )
        written = stages.Stage(
            "reports", "Write", lambda c: calls.append("reports"), True
        )
        with mock.patch.object(reproduce, "STAGES", (written, drawn)):
            arguments = ["--yes", "--result-root", self.temporary.name]
            self.assertEqual(reproduce.main(arguments), 0)
            self.assertEqual(reproduce.main(arguments), 0)
        self.assertEqual(calls, ["reports", "figures", "figures"])


class ComplianceStageTests(unittest.TestCase):
    def test_an_ibsi2_failure_is_reported_and_the_run_goes_on(self) -> None:
        def fake_bench(*arguments, step, **options):
            if "generate-ibsi2-candidates" in arguments:
                raise stages.StageError("IBSI 2 candidate maps failed with exit code 1")

        with tempfile.TemporaryDirectory() as temporary:
            context = stages.Context(
                result_root=Path(temporary),
                machine_id="m",
                quick=True,
                screens=False,
                yes=True,
            )
            with mock.patch.object(stages, "bench", side_effect=fake_bench):
                self.assertFalse(stages.compliance(context))
        self.assertIn("IBSI 2 conformance did not finish", context.notes[0])

    def test_an_ibsi1_failure_stops_the_run(self) -> None:
        def fake_bench(*arguments, step, **options):
            raise stages.StageError("IBSI 1 conformance failed with exit code 1")

        with tempfile.TemporaryDirectory() as temporary:
            context = stages.Context(
                result_root=Path(temporary),
                machine_id="m",
                quick=True,
                screens=False,
                yes=True,
            )
            with mock.patch.object(stages, "bench", side_effect=fake_bench):
                with self.assertRaises(stages.StageError):
                    stages.compliance(context)


class ReportAndFigureStageTests(unittest.TestCase):
    def run_failing(self, stage, *, quick: bool) -> tuple[stages.Context, object]:
        failure = stages.StageError("figures failed with exit code 1")
        context = stages.Context(
            result_root=Path("."), machine_id="m", quick=quick, screens=False, yes=True
        )
        with (
            mock.patch.object(stages, "run", side_effect=failure),
            mock.patch.object(stages, "bench", side_effect=failure),
            mock.patch("bench.figures.style.require_font"),
        ):
            return context, stage(context)

    def test_a_full_run_notes_the_failure_and_goes_on_to_its_package(self) -> None:
        for stage in (stages.reports, stages.figures):
            context, finished = self.run_failing(stage, quick=False)
            self.assertFalse(finished)
            self.assertIn("The result package does not need them", context.notes[0])

    def test_a_quick_run_stops_on_the_failure(self) -> None:
        for stage in (stages.reports, stages.figures):
            with self.assertRaises(stages.StageError):
                self.run_failing(stage, quick=True)


class IBSI2MemoryCapTests(unittest.TestCase):
    def candidate_options(self, system: str) -> dict:
        calls = {}

        def fake_bench(*arguments, step, **options):
            calls[arguments[1]] = options

        context = stages.Context(
            result_root=Path("."), machine_id="m", quick=True, screens=False, yes=True
        )
        with (
            mock.patch.object(stages.platform, "system", return_value=system),
            mock.patch.object(stages, "bench", side_effect=fake_bench),
            mock.patch.object(stages, "address_space_cap", return_value="cap"),
            mock.patch.object(Path, "is_dir", return_value=True),
        ):
            stages.compliance(context)
        return calls

    def test_linux_caps_only_the_ibsi2_candidate_maps(self) -> None:
        calls = self.candidate_options("Linux")
        self.assertEqual(calls["generate-ibsi2-candidates"], {"preexec_fn": "cap"})
        self.assertEqual(calls["run-ibsi1"], {})

    def test_other_systems_run_without_a_cap(self) -> None:
        for system in ("Darwin", "Windows"):
            calls = self.candidate_options(system)
            self.assertEqual(calls["generate-ibsi2-candidates"], {})

    @unittest.skipUnless(sys.platform == "linux", "RLIMIT_AS works only on Linux")
    def test_the_cap_turns_a_large_allocation_into_memory_error(self) -> None:
        result = subprocess.run(
            [sys.executable, "-c", "bytearray(2 * 1024**3)"],
            preexec_fn=stages.address_space_cap(1024**3),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("MemoryError", result.stderr)


class WorkspaceStageTests(unittest.TestCase):
    def build_environment(self, system: str) -> dict[str, str] | None:
        context = stages.Context(
            result_root=Path("."), machine_id="m", quick=True, screens=False, yes=True
        )
        with (
            mock.patch.object(stages.platform, "system", return_value=system),
            mock.patch.object(stages, "run") as fake_run,
            mock.patch.object(stages.release_lock, "verify"),
        ):
            stages.workspace(context)
        return fake_run.call_args.kwargs["env"]

    def test_linux_builds_without_numpy_avx512(self) -> None:
        env = self.build_environment("Linux")
        self.assertEqual(env["NPY_DISABLE_CPU_FEATURES"], stages.NUMPY_AVX512_OFF)

    def test_other_systems_build_with_the_normal_environment(self) -> None:
        self.assertIsNone(self.build_environment("Darwin"))
        self.assertIsNone(self.build_environment("Windows"))


class QuickLaunchTests(unittest.TestCase):
    def test_quick_commands_use_the_screen_contract_on_small_cases(self) -> None:
        workspace = {
            "launch_policy": {
                "speed_guardrail_baseline": "pictologics",
                "checkpoint_interval_tasks": 25,
                "per_call_timeout_seconds": 1800,
            },
            "screen_launch_policy": {"per_call_timeout_seconds": 600},
            "adapter_order": ["pictologics"],
            "endpoint_contract": {"path": "configs/benchmark/main.json"},
            "screen_contract": {"path": "configs/benchmark/screen.json"},
            "task_inventory": {
                "fresh_process_repeats": 3,
                "measured_calls_per_process": 3,
                "adapter_count": 1,
                "family_count": 5,
            },
            "screen_task_inventory": {
                "fresh_process_repeats": 1,
                "measured_calls_per_process": 1,
                "adapter_count": 1,
                "family_count": 5,
            },
            "datasets": {pillar: {"case_count": 100} for pillar in stages.PILLARS},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo" / "data" / "benchmark"
            commands = build_commands(
                root,
                workspace,
                result_root=Path(temporary) / "results",
                dry_run=True,
                machine_id="machine",
                quick=True,
            )
        first = commands[0]
        self.assertTrue(
            first[first.index("--endpoint-contract") + 1].endswith("screen.json")
        )
        self.assertIn(
            "/quick/", first[first.index("--report-dir") + 1].replace("\\", "/")
        )
        self.assertEqual(first[first.index("--timeout") + 1], "300.0")
        self.assertEqual(first[first.index("--sizes") + 1], "32,64")
        self.assertEqual(first[first.index("--project-total-tasks") + 1], str(12 * 5))


def _context(result_root: Path, **options) -> stages.Context:
    return stages.Context(
        result_root=result_root,
        machine_id="machine",
        quick=False,
        screens=False,
        yes=True,
        **options,
    )


class PictologicsOnlyStageTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.full = _context(self.root)
        self.solo = _context(self.root, pictologics_only=True)

    def test_the_layout_is_that_of_the_full_run_with_its_own_stage_records(
        self,
    ) -> None:
        # The same depth as the full run keeps the Windows path budget.
        for context in (self.full, self.solo):
            self.assertEqual(context.run_root, self.root / "machine")
            self.assertEqual(
                context.compliance_root, self.root / "machine" / "compliance"
            )
        self.assertNotEqual(
            stages._release_digest(self.full), stages._release_digest(self.solo)
        )

    def test_a_machine_folder_never_holds_both_kinds_of_run(self) -> None:
        stages.claim_machine_folder(self.solo)
        stages.claim_machine_folder(self.solo)
        with self.assertRaisesRegex(stages.StageError, "holds a pictologics-only run"):
            stages.claim_machine_folder(self.full)
        other = _context(self.root / "other")
        stages.claim_machine_folder(other)
        with self.assertRaisesRegex(stages.StageError, "holds a full run"):
            stages.claim_machine_folder(replace(other, pictologics_only=True))

    def test_the_stage_records_name_the_kind_without_run_kind_json(self) -> None:
        markers = stages.Markers(self.solo)
        markers.mark("inputs")
        self.assertEqual(
            stages.recorded_run_kind(self.solo.machine_root, self.solo),
            "pictologics_only",
        )
        with self.assertRaisesRegex(stages.StageError, "holds a pictologics-only run"):
            stages.claim_machine_folder(self.full)

    def test_a_full_run_from_before_the_option_keeps_its_folder(self) -> None:
        (self.root / "machine" / "pillar1_morphology").mkdir(parents=True)
        stages.claim_machine_folder(self.full)
        with self.assertRaisesRegex(stages.StageError, "holds a full run"):
            stages.claim_machine_folder(self.solo)
        self.assertFalse((self.root / "machine" / stages.RUN_KIND_FILE).exists())

    def test_only_the_screens_and_the_figures_are_left_out(self) -> None:
        skipped = [s.name for s in stages.STAGES if not stages.applies(s, self.solo)]
        self.assertEqual(skipped, ["screens", "figures"])
        skipped = [s.name for s in stages.STAGES if not stages.applies(s, self.full)]
        self.assertEqual(skipped, ["screens"])

    def problems(
        self,
        context: stages.Context,
        *,
        system: str | None = None,
        arial: bool = True,
    ) -> str:
        font = RuntimeError("figures require the Arial font")
        patches = [
            mock.patch.object(stages, "REPO", self.root),
            mock.patch.object(
                stages, "native_platform_key", return_value="Linux-x86_64"
            ),
            mock.patch.object(
                stages, "_compiler_problems", return_value=["install a compiler"]
            ),
            mock.patch.object(stages.shutil, "which", return_value="/usr/bin/git"),
            mock.patch.object(
                stages.shutil,
                "disk_usage",
                return_value=SimpleNamespace(free=100 * stages.GIB),
            ),
            mock.patch("scripts.launch_benchmark._known_sync_root", return_value=None),
            mock.patch(
                "bench.figures.style.require_font", side_effect=None if arial else font
            ),
        ]
        if system:
            patches.append(
                mock.patch.object(stages.platform, "system", return_value=system)
            )
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            try:
                stages.prerequisites(context)
            except stages.StageError as exc:
                return str(exc)
        return ""

    def test_no_c_compiler_is_needed(self) -> None:
        self.assertIn("install a compiler", self.problems(self.full))
        self.assertEqual(self.problems(self.solo), "")
        # Only a passed check claims the machine folder.
        kind = json.loads((self.root / "machine" / stages.RUN_KIND_FILE).read_text())
        self.assertEqual(kind, {"run_kind": "pictologics_only"})

    def test_a_missing_arial_stops_the_first_stage_with_its_install_command(
        self,
    ) -> None:
        # The conformance reports draw figures, so a missing font would stop
        # the run an hour later, at the conformance stage.
        linux = self.problems(self.solo, system="Linux", arial=False)
        self.assertIn("sudo apt install ttf-mscorefonts-installer", linux)
        for system in ("Darwin", "Windows"):
            problems = self.problems(self.solo, system=system, arial=False)
            self.assertIn("install the Arial font", problems)
        self.assertFalse((self.root / "machine" / stages.RUN_KIND_FILE).exists())

    def test_an_old_system_stops_the_first_stage(self) -> None:
        # The full run needs newer systems than the Pictologics-only run.
        for system, old, newer in (
            ("Darwin", (12, 7), "macOS 13.0"),
            ("Linux", (2, 27), "glibc 2.28"),
        ):
            with mock.patch.object(stages, "_system_version", return_value=old):
                problems = self.problems(self.full, system=system)
                self.assertIn(f"this run needs {newer} or later", problems)
                self.assertEqual(self.problems(self.solo, system=system), "")

    def test_system_versions_are_read_as_major_and_minor(self) -> None:
        for mac, expected in (("15", (15, 0)), ("14.6.1", (14, 6)), ("", None)):
            with mock.patch.object(
                stages.platform, "mac_ver", return_value=(mac, ("", "", ""), "")
            ):
                self.assertEqual(stages._system_version("Darwin"), expected)
        for libc, expected in ((("glibc", "2.39"), (2, 39)), (("", ""), None)):
            with mock.patch.object(stages.platform, "libc_ver", return_value=libc):
                self.assertEqual(stages._system_version("Linux"), expected)
        self.assertIsNone(stages._system_version("Windows"))

    def test_a_long_windows_result_path_stops_the_first_stage(self) -> None:
        # The launcher checks the same path only when the timing run starts.
        long = replace(
            self.solo, result_root=self.root / ("r" * 80), machine_id="m" * 64
        )
        problems = self.problems(long, system="Windows")
        self.assertIn("Windows allows 240 for this benchmark", problems)
        self.assertIn("settings.json", problems)
        self.assertEqual(self.problems(self.solo, system="Windows"), "")

    def test_the_first_stage_measures_paths_as_the_launcher_does(self) -> None:
        workspace = {
            "datasets": {},
            "task_inventory": {
                "fresh_process_repeats": 3,
                "totals": {"eligible_calculation_tasks": 0},
            },
        }
        for pillar, folder in launch_benchmark.PILLARS:
            (self.root / folder).mkdir()
            (self.root / folder / "manifest.json").write_text('{"files": []}')
            workspace["datasets"][pillar] = {"path": folder}
        preflight = launch_benchmark._result_preflight(
            self.root,
            workspace,
            result_root=self.root / "results",
            machine_id="machine-id",
            allow_synced_results=True,
        )
        self.assertEqual(
            stages.longest_result_path(self.root / "results" / "machine-id"),
            preflight["estimated_max_path_chars"],
        )

    def test_quick_runs_and_screens_are_measured_in_their_own_folders(
        self,
    ) -> None:
        # The launcher puts a quick run in quick/ and the screens in screen/
        # and screen_one_library_thread/; its own estimate leaves them out.
        main = stages.longest_result_path(self.full.machine_root)
        with mock.patch("scripts.launch_benchmark.WINDOWS_PATH_BUDGET", main):
            self.assertEqual(stages._path_problems(self.full, "Windows"), [])
            for deeper, folder in (
                (replace(self.full, quick=True), "quick"),
                (replace(self.full, screens=True), "screen_one_library_thread"),
            ):
                (problem,) = stages._path_problems(deeper, "Windows")
                length = main + len(folder) + 1
                self.assertIn(f"would have {length} characters", problem)
            self.assertEqual(stages._path_problems(deeper, "Linux"), [])

    def test_only_the_pictologics_environment_is_built(self) -> None:
        profiles = {"pictologics": "picto-profile", "mirp": "mirp-profile"}
        with (
            mock.patch("bench.env.load_runtime_profiles", return_value=profiles),
            mock.patch("bench.env.create_profile") as create,
            mock.patch.object(stages, "bench") as verify,
        ):
            stages.environments(self.solo)
        create.assert_called_once_with("picto-profile")
        self.assertEqual(
            verify.call_args.args, ("env", "verify", "--profiles", "pictologics")
        )

    def test_conformance_runs_for_pictologics_alone(self) -> None:
        calls = []

        def fake_bench(*arguments, step, **options):
            calls.append(arguments)

        with (
            mock.patch.object(stages, "bench", side_effect=fake_bench),
            mock.patch.object(Path, "is_dir", return_value=False),
        ):
            self.assertTrue(stages.compliance(self.solo))
        self.assertEqual(len(calls), 6)
        for arguments in calls:
            self.assertEqual(arguments[-2:], ("--adapters", "pictologics"))
            output = arguments[arguments.index("--output-dir") + 1]
            self.assertTrue(Path(output).is_relative_to(self.solo.compliance_root))

    def test_the_timing_stage_uses_the_pictologics_launcher(self) -> None:
        context = replace(self.solo, host_profile=self.root / "host_profile.json")
        with mock.patch.object(
            stages.subprocess, "run", return_value=SimpleNamespace(returncode=0)
        ) as fake:
            stages.timing_run(context)
        command = fake.call_args.args[0]
        self.assertEqual(command[1:3], ["-m", "bench.reproduce.pictologics_only"])
        self.assertIn("--execute", command)


class PictologicsOnlyLaunchTests(unittest.TestCase):
    WORKSPACE = {
        "launch_policy": {
            "speed_guardrail_baseline": "pictologics",
            "checkpoint_interval_tasks": 25,
            "per_call_timeout_seconds": 1800,
        },
        "adapter_order": ["pictologics", "mirp"],
        "endpoint_contract": {"path": "configs/benchmark/main.json"},
        "task_inventory": {
            "fresh_process_repeats": 3,
            "measured_calls_per_process": 3,
            "adapter_count": 2,
            "family_count": 5,
        },
        "datasets": {pillar: {"case_count": 10} for pillar in stages.PILLARS},
    }

    def test_only_the_libraries_run_id_and_counters_change(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo" / "data" / "benchmark"
            commands = build_commands(
                root,
                self.WORKSPACE,
                result_root=Path(temporary) / "results",
                dry_run=False,
                machine_id="machine",
            )
            solo = pictologics_only.pictologics_commands(commands, self.WORKSPACE)
        for pillar, original, changed in zip(stages.PILLARS, commands, solo):
            self.assertEqual(len(original), len(changed))
            differing = {
                original[index - 1]
                for index, (old, new) in enumerate(zip(original, changed))
                if old != new
            }
            self.assertLessEqual(differing, set(pictologics_only.CHANGED_OPTIONS))

            def value(option: str, command=changed) -> str:
                return command[command.index(option) + 1]

            self.assertEqual(value("--adapters"), "pictologics")
            self.assertEqual(value("--report-dir"), value("--report-dir", original))
            self.assertEqual(value("--run-id"), f"{pillar}_main_pictologics")
            self.assertEqual(
                value("--endpoint-contract"), value("--endpoint-contract", original)
            )
            self.assertEqual(value("--timeout"), value("--timeout", original))
        # Pillars x cases x groups x repeats, now for one library.
        self.assertEqual(solo[0][solo[0].index("--project-total-tasks") + 1], "450")
        self.assertEqual(solo[2][solo[2].index("--project-task-offset") + 1], "300")

    def test_a_workspace_without_pictologics_is_refused(self) -> None:
        workspace = {**self.WORKSPACE, "adapter_order": ["mirp"]}
        with self.assertRaisesRegex(ValueError, "does not schedule Pictologics"):
            pictologics_only.pictologics_commands([], workspace)

    def test_the_disk_check_reserves_room_for_the_pictologics_results_only(
        self,
    ) -> None:
        inventory = {
            "fresh_process_repeats": 3,
            "supported_families_by_adapter": {
                "pictologics": ["intensity", "morphology", "texture"],
                "mirp": ["intensity", "texture"],
            },
            # 30 cases x 5 supported groups of both libraries x 3 repeats.
            "totals": {"case_count": 30, "eligible_calculation_tasks": 450},
        }
        workspace = {**self.WORKSPACE, "task_inventory": inventory}
        before = json.dumps(workspace, sort_keys=True)
        solo = pictologics_only.pictologics_workspace(workspace)
        self.assertEqual(json.dumps(workspace, sort_keys=True), before)
        # 30 cases x 3 Pictologics groups x 3 repeats; nothing else changes.
        self.assertEqual(
            solo["task_inventory"]["totals"],
            {"case_count": 30, "eligible_calculation_tasks": 270},
        )
        self.assertEqual(
            {**solo["task_inventory"], "totals": inventory["totals"]}, inventory
        )
        self.assertEqual({**solo, "task_inventory": inventory}, workspace)


class IsolationTests(unittest.TestCase):
    def test_timed_code_never_imports_the_runner_or_the_submission_code(self) -> None:
        bound = {*run._EXECUTION_SOURCE_FILES, "bench/benchmark_workspace.py"}
        bound.update(
            f"bench/adapters/{name}_adapter.py"
            for name in ("pictologics", "pyradiomics", "mirp", "medimage", "zrad")
        )
        for relative in sorted(path for path in bound if path.endswith(".py")):
            tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module.startswith(("bench.reproduce", "bench.submission")),
                        relative,
                    )


if __name__ == "__main__":
    unittest.main()
