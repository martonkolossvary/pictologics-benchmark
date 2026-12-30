from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import sqlite3
import sys
import tempfile
import types
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from bench import morphology_split, run
from bench.adapters import base
from bench.env import native_platform_key
from bench.morphology_split import controller, launch, worker
from bench.reproduce import __main__ as reproduce
from bench.reproduce import stages
from bench.reproduce.host_profile import write_host_profile
from bench.submission import package, submit, validate
from scripts.launch_benchmark import build_commands
from tests.test_submission import _ledger

ROOT = Path(__file__).resolve().parents[1]


def _context(result_root: Path, **options) -> stages.Context:
    return stages.Context(
        result_root=result_root,
        machine_id="machine",
        quick=False,
        screens=False,
        yes=True,
        **options,
    )


class TimerTests(unittest.TestCase):
    def clock(self, *times: int):
        return mock.patch.object(worker.time, "perf_counter_ns", side_effect=times)

    def test_each_call_gets_its_own_ombb_and_mvee_time(self) -> None:
        timers = worker.Timers()
        ombb = timers.part("ombb", lambda value: value + 1)
        mvee = timers.part("mvee", lambda: None)

        def compute(state=None):
            ombb(1)
            ombb(2)
            mvee()

        timers.warmup = True
        call = timers.call(compute)
        # Start and stop of each part, for the warmup and for two timed calls.
        with self.clock(0, 5, 5, 6, 6, 9, 0, 100, 100, 300, 300, 1000, *[0] * 6):
            call()
            call("state")
            call()

        summary = timers.summary("pictologics")
        self.assertEqual(
            summary["warmup"],
            {"ombb_sec": 6e-9, "mvee_sec": 3e-9, "ombb_entries": 2, "mvee_entries": 1},
        )
        self.assertEqual(summary["ombb_samples_sec"], [3e-7, 0.0])
        self.assertEqual(summary["mvee_samples_sec"], [7e-7, 0.0])
        self.assertEqual(summary["ombb_entries"], [2, 2])
        self.assertEqual(summary["mvee_entries"], [1, 1])
        self.assertEqual(
            summary["timed_code"]["ombb"],
            "pictologics.features.morphology._get_ombb_features",
        )

    def test_without_a_warmup_every_call_is_a_timed_call(self) -> None:
        timers = worker.Timers()
        timers.call(lambda: None)()
        summary = timers.summary("mirp")
        self.assertIsNone(summary["warmup"])
        self.assertEqual(summary["ombb_samples_sec"], [0.0])

    def test_a_part_returns_its_result_and_counts_only_inside_a_call(self) -> None:
        timers = worker.Timers()
        ombb = timers.part("ombb", lambda value: value * 2)
        self.assertEqual(ombb(21), 42)
        self.assertEqual(timers.calls, [])

    def test_a_failed_part_still_ends_its_time_and_its_call(self) -> None:
        timers = worker.Timers()

        def fail():
            raise ValueError("no hull")

        call = timers.call(timers.part("mvee", fail))
        with self.assertRaises(ValueError):
            call()
        self.assertEqual(timers.calls[0]["mvee_entries"], 1)
        self.assertIsNone(timers.current)


class InstallTests(unittest.TestCase):
    def test_module_functions_get_a_timer(self) -> None:
        module = types.ModuleType("fake_library")
        module.find_box = lambda: "box"
        module.find_ellipsoid = lambda: "ellipsoid"
        module.other = lambda: "other"
        other = module.other
        targets = {
            "fake": {
                "ombb": ("fake_library", None, "find_box"),
                "mvee": ("fake_library", None, "find_ellipsoid"),
            }
        }
        timers = worker.Timers()
        with (
            mock.patch.dict(sys.modules, {"fake_library": module}),
            mock.patch.object(worker, "TARGETS", targets),
        ):
            worker.install("fake", timers)
            compute = timers.call(lambda: (module.find_box(), module.find_ellipsoid()))
            self.assertEqual(compute(), ("box", "ellipsoid"))
        self.assertIs(module.other, other)
        self.assertEqual(timers.calls[0]["ombb_entries"], 1)
        self.assertEqual(timers.calls[0]["mvee_entries"], 1)

    def test_a_class_method_gets_a_timer_only_in_its_own_class(self) -> None:
        # As in MIRP: the OMBB class takes compute from a base class.
        module = types.ModuleType("fake_features")

        class Mesh:
            def compute(self):
                return type(self).__name__

        class Box(Mesh):
            pass

        class Ellipsoid(Mesh):
            def compute(self):
                return "ellipsoid"

        module.Mesh, module.Box, module.Ellipsoid = Mesh, Box, Ellipsoid
        targets = {
            "fake": {
                "ombb": ("fake_features", "Box", "compute"),
                "mvee": ("fake_features", "Ellipsoid", "compute"),
            }
        }
        timers = worker.Timers()
        with (
            mock.patch.dict(sys.modules, {"fake_features": module}),
            mock.patch.object(worker, "TARGETS", targets),
        ):
            worker.install("fake", timers)
        compute = timers.call(
            lambda: (Mesh().compute(), Box().compute(), Ellipsoid().compute())
        )
        self.assertEqual(compute(), ("Mesh", "Box", "ellipsoid"))
        self.assertEqual(timers.calls[0]["ombb_entries"], 1)
        self.assertEqual(timers.calls[0]["mvee_entries"], 1)

    def test_every_split_library_has_both_timers(self) -> None:
        self.assertEqual(set(worker.TARGETS), set(morphology_split.ADAPTERS))
        for parts in worker.TARGETS.values():
            self.assertEqual(tuple(parts), worker.PARTS)

    def test_the_worker_imports_only_the_standard_library_and_the_adapter(self) -> None:
        # The worker runs in the library environments, inside the timed process.
        for name in ("__init__.py", "worker.py"):
            source = (ROOT / "bench" / "morphology_split" / name).read_text("utf-8")
            for node in ast.walk(ast.parse(source)):
                modules = (
                    [node.module or ""]
                    if isinstance(node, ast.ImportFrom)
                    else [alias.name for alias in node.names]
                    if isinstance(node, ast.Import)
                    else []
                )
                for module in modules:
                    self.assertIn(
                        module.split(".")[0],
                        {"__future__", "importlib", "sys", "time", "bench"},
                    )
                    if module.startswith("bench"):
                        self.assertEqual(module, "bench.adapters")


class WorkerTests(unittest.TestCase):
    def test_the_adapter_runs_unchanged_and_its_result_gains_the_times(self) -> None:
        library = types.ModuleType("fake_library")
        library.find_box = lambda: "box"
        library.find_ellipsoid = lambda: "ellipsoid"
        written = []
        adapter = types.ModuleType("bench.adapters.fake_adapter")
        adapter.write_json = written.append

        def adapter_main(argv):
            features, timing = base.run_timed_computation(
                lambda: (library.find_box(), library.find_ellipsoid()),
                iterations=2,
                no_warmup="--no-warmup" in argv,
            )
            adapter.write_json(
                {"adapter": "fake", "features": features, "timing": timing}
            )
            return 0

        adapter.main = adapter_main
        targets = {
            "fake": {
                "ombb": ("fake_library", None, "find_box"),
                "mvee": ("fake_library", None, "find_ellipsoid"),
            }
        }
        # Not mock.patch.dict: it would also drop the modules that the timed
        # call imports for the first time.
        for name, module in (
            ("fake_library", library),
            ("bench.adapters.fake_adapter", adapter),
        ):
            sys.modules[name] = module
            self.addCleanup(sys.modules.pop, name, None)
        for arguments, warmup in ((["--timed"], True), (["--no-warmup"], False)):
            written.clear()
            library.find_box = lambda: "box"
            library.find_ellipsoid = lambda: "ellipsoid"
            adapter.write_json = written.append
            with (
                mock.patch.object(worker, "TARGETS", targets),
                # The worker replaces this function; the patch puts it back.
                mock.patch.object(
                    base, "run_timed_computation", base.run_timed_computation
                ),
            ):
                code = worker.main(["bench.adapters.fake_adapter", *arguments])
            self.assertEqual(code, 0)
            (payload,) = written
            self.assertEqual(payload["features"], ("box", "ellipsoid"))
            split = payload["morphology_split"]
            self.assertEqual(split["ombb_entries"], [1, 1])
            self.assertEqual(split["mvee_entries"], [1, 1])
            self.assertEqual(split["warmup"] is not None, warmup)
            for total, ombb, mvee in zip(
                payload["timing"]["duration_samples_sec"],
                split["ombb_samples_sec"],
                split["mvee_samples_sec"],
            ):
                self.assertLessEqual(ombb + mvee, total)

    def test_a_library_without_timers_is_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "no OMBB and MVEE timers"):
            worker.main(["bench.adapters.zrad_adapter"])


class ControllerTests(unittest.TestCase):
    COMMAND = ["python", "-m", "bench.adapters.mirp_adapter", "--image", "i.nii.gz"]

    def setUp(self) -> None:
        # controller.main replaces two attributes of the release controller
        # for its whole process.  These patches put them back after each test,
        # so no later test starts its processes through the timer worker.
        for name in ("_run_process_command", "_EXECUTION_SOURCE_FILES"):
            patcher = mock.patch.object(run, name, getattr(run, name))
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_worker_goes_in_front_of_the_adapter_module(self) -> None:
        self.assertEqual(
            controller.worker_command(self.COMMAND),
            [
                "python",
                "-m",
                "bench.morphology_split.worker",
                "bench.adapters.mirp_adapter",
                "--image",
                "i.nii.gz",
            ],
        )
        # The controller finds a left-over adapter by this argument.
        self.assertTrue(
            any(
                argument.startswith("bench.adapters.")
                for argument in controller.worker_command(self.COMMAND)
            )
        )
        with self.assertRaisesRegex(ValueError, "not an adapter command"):
            controller.worker_command(["python", "-m", "bench.cli", "run"])

    def test_the_release_controller_starts_the_worker_for_each_task(self) -> None:
        started = []

        def start(command, **options):
            started.append((command, options))
            return "out", "err", {}

        def controller_run(argv):
            # What the release controller does for each task.
            return run._run_process_command(self.COMMAND, adapter_name="mirp")

        with (
            mock.patch.object(run, "_run_process_command", start),
            mock.patch.object(controller.cli, "main", side_effect=controller_run),
        ):
            self.assertEqual(controller.main(["run"]), ("out", "err", {}))
        ((command, options),) = started
        self.assertEqual(command, controller.worker_command(self.COMMAND))
        self.assertEqual(options, {"adapter_name": "mirp"})

    def test_the_split_code_joins_the_bound_timing_code_of_a_run(self) -> None:
        # A changed timer then stops a run and a resume, as a changed adapter does.
        release = run._benchmark_execution_sources(["mirp"])
        with mock.patch.object(
            controller.cli,
            "main",
            side_effect=lambda argv: run._benchmark_execution_sources(["mirp"]),
        ):
            bound = controller.main(["run"])
        self.assertEqual(
            sorted(set(bound) - set(release)),
            [
                "bench/morphology_split/__init__.py",
                "bench/morphology_split/controller.py",
                "bench/morphology_split/worker.py",
            ],
        )
        self.assertEqual(
            bound["bench/morphology_split/worker.py"],
            hashlib.sha256(
                (ROOT / "bench" / "morphology_split" / "worker.py").read_bytes()
            ).hexdigest(),
        )
        self.assertEqual({path: bound[path] for path in release}, release)


class LaunchTests(unittest.TestCase):
    WORKSPACE = {
        "launch_policy": {
            "speed_guardrail_baseline": "pictologics",
            "checkpoint_interval_tasks": 25,
            "per_call_timeout_seconds": 1800,
        },
        "adapter_order": ["pictologics", "pyradiomics", "mirp", "medimage", "zrad"],
        "endpoint_contract": {"path": "configs/benchmark/main.json"},
        "task_inventory": {
            "fresh_process_repeats": 3,
            "measured_calls_per_process": 3,
            "adapter_count": 5,
            "family_count": 6,
            "totals": {"case_count": 30, "eligible_calculation_tasks": 2700},
        },
        "datasets": {pillar: {"case_count": 10} for pillar in stages.PILLARS},
    }

    def test_only_the_controller_libraries_group_run_id_and_counters_change(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            commands = build_commands(
                Path(temporary) / "repo" / "data" / "benchmark",
                self.WORKSPACE,
                result_root=Path(temporary) / "results",
                dry_run=False,
                machine_id="machine",
            )
            split = launch.split_commands(commands, self.WORKSPACE)
        for pillar, original, changed in zip(stages.PILLARS, commands, split):
            self.assertEqual(len(original), len(changed))
            differing = {
                original[index - 1]
                for index, (old, new) in enumerate(zip(original, changed))
                if old != new
            }
            # The first pillar keeps its task offset of zero.
            self.assertLessEqual(differing, {"-m", *launch.CHANGED_OPTIONS})

            def value(option: str, command=changed) -> str:
                return command[command.index(option) + 1]

            self.assertEqual(value("-m"), "bench.morphology_split.controller")
            self.assertEqual(value("--adapters"), "pictologics,mirp,medimage")
            self.assertEqual(value("--families"), "group_morphology")
            self.assertEqual(value("--run-id"), f"{pillar}_main_morphology_split")
            self.assertEqual(value("--report-dir"), value("--report-dir", original))
            self.assertEqual(value("--timeout"), value("--timeout", original))
        # Pillars x cases x repeats, for three libraries and one group.
        self.assertEqual(split[0][split[0].index("--project-total-tasks") + 1], "270")
        self.assertEqual(split[2][split[2].index("--project-task-offset") + 1], "180")

    def test_a_workspace_without_a_split_library_is_refused(self) -> None:
        workspace = {**self.WORKSPACE, "adapter_order": ["pictologics", "mirp"]}
        with self.assertRaisesRegex(ValueError, "does not schedule"):
            launch.split_commands([], workspace)

    def test_the_disk_check_reserves_room_for_the_split_results_only(self) -> None:
        before = json.dumps(self.WORKSPACE, sort_keys=True)
        split = launch.split_workspace(self.WORKSPACE)
        self.assertEqual(json.dumps(self.WORKSPACE, sort_keys=True), before)
        # 30 cases x 3 libraries x 3 repeats.
        self.assertEqual(
            split["task_inventory"]["totals"],
            {"case_count": 30, "eligible_calculation_tasks": 270},
        )


class StageTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.split = _context(self.root, morphology_split=True)

    def test_the_run_has_its_own_kind_scope_and_stage_records(self) -> None:
        self.assertEqual(self.split.run_kind, "morphology_split")
        self.assertEqual(self.split.scope, "morphology-split")
        digests = {
            stages._release_digest(context)
            for context in (
                self.split,
                replace(self.split, quick=True),
                _context(self.root),
                _context(self.root, pictologics_only=True),
            )
        }
        self.assertEqual(len(digests), 4)

    def test_a_machine_folder_never_holds_a_split_run_and_another_run(self) -> None:
        stages.claim_machine_folder(self.split)
        stages.claim_machine_folder(self.split)
        for other in (_context(self.root), _context(self.root, pictologics_only=True)):
            with self.assertRaisesRegex(
                stages.StageError, "holds a morphology-split run"
            ):
                stages.claim_machine_folder(other)

    def test_conformance_reports_and_figures_are_left_out(self) -> None:
        skipped = [s.name for s in stages.STAGES if not stages.applies(s, self.split)]
        self.assertEqual(
            skipped, ["references", "compliance", "screens", "reports", "figures"]
        )
        quick = replace(self.split, quick=True)
        skipped = [s.name for s in stages.STAGES if not stages.applies(s, quick)]
        self.assertEqual(skipped[-2:], ["package", "submit"])

    def test_no_c_compiler_and_no_arial_are_needed(self) -> None:
        # The run builds no PyRadiomics and skips every stage that draws a figure.
        font = RuntimeError("figures require the Arial font")
        with (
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
            mock.patch("bench.figures.style.require_font", side_effect=font),
        ):
            stages.prerequisites(self.split)
            with self.assertRaisesRegex(stages.StageError, "install a compiler"):
                stages.prerequisites(_context(self.root / "full"))

    def test_only_the_three_split_environments_are_built(self) -> None:
        profiles = {
            name: f"{name}-profile"
            for name in ("pictologics", "pyradiomics", "mirp", "medimage", "zrad")
        }
        with (
            mock.patch("bench.env.load_runtime_profiles", return_value=profiles),
            mock.patch("bench.env.create_profile") as create,
            mock.patch.object(stages, "bench") as verify,
        ):
            stages.environments(self.split)
        self.assertEqual(
            [call.args[0] for call in create.call_args_list],
            ["pictologics-profile", "mirp-profile", "medimage-profile"],
        )
        self.assertEqual(
            verify.call_args.args,
            ("env", "verify", "--profiles", "pictologics", "mirp", "medimage"),
        )

    def test_a_full_run_still_checks_every_environment(self) -> None:
        profiles = {"pictologics": "p", "mirp": "m"}
        with (
            mock.patch("bench.env.load_runtime_profiles", return_value=profiles),
            mock.patch("bench.env.create_profile"),
            mock.patch.object(stages, "bench") as verify,
        ):
            stages.environments(_context(self.root))
        self.assertEqual(verify.call_args.args, ("env", "verify"))

    def test_the_timing_stage_uses_the_split_launcher(self) -> None:
        context = replace(self.split, host_profile=self.root / "host_profile.json")
        with mock.patch.object(
            stages.subprocess, "run", return_value=SimpleNamespace(returncode=0)
        ) as fake:
            stages.timing_run(context)
        command = fake.call_args.args[0]
        self.assertEqual(command[1:3], ["-m", "bench.morphology_split.launch"])
        self.assertIn("--execute", command)


class SettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        patcher = mock.patch.object(
            reproduce, "SETTINGS", Path(self.temporary.name) / "settings.json"
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def arguments(self, **options):
        values = {
            "yes": True,
            "result_root": self.temporary.name,
            "machine_id": None,
            "quick": False,
            "screens": False,
            "pictologics_only": False,
            "morphology_split": False,
        }
        return argparse.Namespace(**{**values, **options})

    def test_a_split_run_suggests_its_own_result_folder(self) -> None:
        arguments = self.arguments(morphology_split=True, result_root=None)
        with mock.patch.object(Path, "home", return_value=Path(self.temporary.name)):
            settings = reproduce._settings(arguments)
        self.assertEqual(Path(settings["result_root"]).name, "morphology-split-results")
        self.assertTrue(settings["morphology_split"])

    def test_a_split_folder_keeps_its_mode_and_takes_no_other_mode(self) -> None:
        reproduce._settings(self.arguments(morphology_split=True))
        # The resume command may leave out the option.
        self.assertTrue(reproduce._settings(self.arguments())["morphology_split"])
        with self.assertRaisesRegex(stages.StageError, "pictologics_only"):
            reproduce._settings(self.arguments(pictologics_only=True))

    def test_a_clone_of_another_run_takes_no_split_run(self) -> None:
        reproduce._settings(self.arguments())
        with self.assertRaisesRegex(stages.StageError, "morphology_split"):
            reproduce._settings(self.arguments(morphology_split=True))

    def test_the_split_run_is_refused_with_the_other_modes(self) -> None:
        for option in ("--pictologics-only", "--screens"):
            with self.assertRaises(SystemExit):
                reproduce.main(["--morphology-split", option, "--status"])


class PackageTests(unittest.TestCase):
    """A split package holds the morphology tasks of three libraries with their times."""

    LIBRARIES = ("pictologics", "pyradiomics", "mirp", "medimage", "zrad")

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.repo = self.root / "repo"
        (self.repo / "reproducibility").mkdir(parents=True)
        (self.repo / "submissions").mkdir()
        locks = {
            name: f"reproducibility/environment-locks/{native_platform_key().lower()}/"
            f"{name}.txt"
            for name in self.LIBRARIES
        }
        files = {
            "configs/benchmark/main.json": "c" * 64,
            **{f"configs/adapters/{name}.yaml": "1" * 64 for name in self.LIBRARIES},
            **{path: "e" * 64 for path in locks.values()},
        }
        lock = self.repo / "reproducibility" / "release-lock.json"
        # Five libraries and six groups with two tasks each in every pillar.
        lock.write_text(
            json.dumps(
                {
                    "files": files,
                    "workspace": {
                        "scheduled_tasks": dict.fromkeys(package.PILLARS, 60)
                    },
                }
            ),
            encoding="utf-8",
        )
        (self.repo / "submissions" / "accepted_releases.json").write_text(
            json.dumps(
                {"release_lock_sha256": [hashlib.sha256(lock.read_bytes()).hexdigest()]}
            ),
            encoding="utf-8",
        )
        self.result_root = self.root / "results"
        environments = {}
        for name, path in locks.items():
            folder = self.root / "env" / name
            folder.mkdir(parents=True)
            (folder / "environment.json").write_text(
                json.dumps(
                    {
                        "environment_lock": {
                            "path": path,
                            "sha256": "e" * 64,
                            "freeze_sha256": "d" * 64,
                        },
                        "freeze_sha256": "d" * 64,
                    }
                ),
                encoding="utf-8",
            )
            environments[name] = SimpleNamespace(folder=folder)
        for patcher in (
            mock.patch.object(package, "REPO", self.repo),
            mock.patch.object(
                package, "load_runtime_profiles", return_value=environments
            ),
            mock.patch.object(
                package, "env_dir_for_profile", side_effect=lambda p: p.folder
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_folder(
        self,
        *,
        adapters=morphology_split.ADAPTERS,
        run_kind: str = "main_morphology_split",
        family: str = "group_morphology",
        mvee: float = 0.5,
    ) -> Path:
        machine_root = self.result_root / "machine-a"
        write_host_profile(machine_root / "host_profile.json", "machine-a")
        for pillar in package.PILLARS:
            run_dir = machine_root / pillar
            records = [
                {
                    "task_status": "measured",
                    "adapter": adapter,
                    "workload": f"family:{family}",
                    "family": family,
                    "endpoint_contract_sha256": "c" * 64,
                    "run_id": f"{pillar}_{run_kind}",
                    "duration_median_sec": 1.0,
                    "duration_samples_sec": [1.0, 1.0, 1.0],
                    "cpu_time_median_sec": 0.5,
                }
                for adapter in adapters
                for _ in range(2)
            ]
            _ledger(run_dir, records)
            (run_dir / "run_spec.json").write_text("{}", encoding="utf-8")
            # As the controller: one payload file for each task, bound by hash.
            for ordinal in range(len(records)):
                task_id = f"{ordinal:012d}-task"
                payload = run_dir / "records" / "case" / f"x_rep1_{task_id[:12]}.json"
                payload.parent.mkdir(parents=True, exist_ok=True)
                payload.write_text(
                    json.dumps(
                        {
                            "morphology_split": {
                                "ombb_samples_sec": [0.25] * 3,
                                "mvee_samples_sec": [mvee] * 3,
                                "ombb_entries": [1] * 3,
                                "mvee_entries": [1] * 3,
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                with closing(sqlite3.connect(run_dir / "benchmark.sqlite3")) as ledger:
                    ledger.execute(
                        "UPDATE tasks SET task_id = ?, payload_sha256 = ? "
                        "WHERE ordinal = ?",
                        (
                            task_id,
                            hashlib.sha256(payload.read_bytes()).hexdigest(),
                            ordinal,
                        ),
                    )
                    ledger.commit()
        return machine_root

    def build(self, **options) -> Path:
        return package.build_package(
            self.run_folder(**options), self.result_root, scope="morphology-split"
        )

    def test_a_split_package_passes_its_check(self) -> None:
        folder = self.build()

        self.assertRegex(folder.name, r"^\d{4}-\d{2}-\d{2}-morphology-split$")
        self.assertEqual(validate.validate(self.repo, folder), [])
        self.assertEqual(
            sorted(path.name for path in (folder / "environment").iterdir()),
            ["medimage.json", "mirp.json", "pictologics.json"],
        )
        summary = json.loads((folder / "submission.json").read_text("utf-8"))
        self.assertEqual(summary["scope"], "morphology-split")
        tasks = gzip.decompress(
            (folder / "pillar1_morphology" / "tasks.jsonl.gz").read_bytes()
        )
        row = json.loads(tasks.decode().splitlines()[0])
        self.assertEqual(row["split"]["mvee_samples_sec"], [0.5, 0.5, 0.5])

    def test_a_changed_payload_file_stops_the_package(self) -> None:
        machine_root = self.run_folder()
        payload = next((machine_root / "pillar1_morphology" / "records").rglob("*"))
        payload = next(payload.iterdir()) if payload.is_dir() else payload
        payload.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(package.PackageError, "missing or changed"):
            package.build_package(
                machine_root, self.result_root, scope="morphology-split"
            )

    def test_the_check_finds_times_that_do_not_fit_the_call(self) -> None:
        # OMBB and MVEE together cannot take longer than the whole call.
        problems = "\n".join(validate.validate(self.repo, self.build(mvee=0.9)))
        self.assertIn(
            "pillar1_morphology: 6 measured tasks have no valid OMBB and MVEE times",
            problems,
        )

    def test_the_check_finds_another_library_group_and_kind_of_run(self) -> None:
        folder = self.build(
            adapters=("pictologics", "mirp", "zrad"),
            run_kind="main",
            family="group_texture",
        )
        problems = "\n".join(validate.validate(self.repo, folder))
        self.assertIn(
            "pillar1_morphology: 2 tasks are not morphology-split tasks", problems
        )
        self.assertIn("pillar1_morphology: 6 tasks are not morphology tasks", problems)
        self.assertIn(
            "pillar1_morphology: the run IDs of 6 tasks do not fit the scope", problems
        )

    def test_a_split_package_must_hold_every_task(self) -> None:
        folder = self.build(adapters=("pictologics", "mirp"))
        problems = "\n".join(validate.validate(self.repo, folder))
        self.assertIn("pillar1_morphology: 4 tasks; the release schedules 6", problems)

    def test_split_records_cannot_pass_as_a_full_run(self) -> None:
        machine_root = self.run_folder()
        folder = package.build_package(machine_root, self.result_root)
        problems = "\n".join(validate.validate(self.repo, folder))
        self.assertIn(
            "pillar1_morphology: the run IDs of 6 tasks do not fit the scope all",
            problems,
        )

    def test_a_split_package_is_sent_to_its_own_folder_and_branch(self) -> None:
        folder = self.build()
        date = folder.name[:10]
        calls: dict = {"gh": [], "git": []}

        def gh(*arguments: str) -> str:
            calls["gh"].append(arguments)
            return "owner" if arguments[:2] == ("api", "user") else "url"

        with (
            mock.patch.object(submit, "repository", return_value="owner/benchmark"),
            mock.patch.object(submit.shutil, "which", return_value="gh"),
            mock.patch.object(
                submit.subprocess, "run", return_value=SimpleNamespace(returncode=0)
            ),
            mock.patch.object(submit, "_gh", side_effect=gh),
            mock.patch.object(
                submit, "_git", side_effect=lambda *a, cwd: calls["git"].append(a)
            ),
        ):
            submit.submit(folder)

        self.assertIn(
            ("checkout", "-b", f"results-machine-a-{date}-morphology-split"),
            calls["git"],
        )
        self.assertIn(
            ("commit", "-m", "Add morphology split results from machine-a"),
            calls["git"],
        )
        (create,) = [call for call in calls["gh"] if call[:2] == ("pr", "create")]
        self.assertEqual(
            create[create.index("--title") + 1],
            f"Morphology split results from machine-a ({date})",
        )


if __name__ == "__main__":
    unittest.main()
