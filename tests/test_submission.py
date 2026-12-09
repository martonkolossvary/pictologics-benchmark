from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from bench.env import native_platform_key
from bench.reproduce import stages
from bench.reproduce.host_profile import write_host_profile
from bench.submission import package, submit, validate

ROOT = Path(__file__).resolve().parents[1]
LOCK_FILE = (
    f"reproducibility/environment-locks/{native_platform_key().lower()}/fake.txt"
)
ENVIRONMENT_LOCK = {"path": LOCK_FILE, "sha256": "e" * 64, "freeze_sha256": "d" * 64}


def _ledger(run_dir: Path, records: list[dict]) -> None:
    run_dir.mkdir(parents=True)
    with closing(sqlite3.connect(run_dir / "benchmark.sqlite3")) as database:
        database.execute(
            "CREATE TABLE tasks (task_id TEXT, ordinal INTEGER, status TEXT, "
            "attempt INTEGER, payload_sha256 TEXT, record_json TEXT)"
        )
        database.execute("CREATE TABLE metadata (key TEXT, value TEXT)")
        for ordinal, record in enumerate(records):
            database.execute(
                "INSERT INTO tasks VALUES (?, ?, ?, ?, ?, ?)",
                (
                    f"task-{ordinal}",
                    ordinal,
                    "measured",
                    1,
                    "a" * 64,
                    json.dumps(record),
                ),
            )
        database.executemany(
            "INSERT INTO metadata VALUES (?, ?)",
            [("run_status", "completed"), ("run_fingerprint", "f" * 64)],
        )
        database.commit()


class SubmissionPackageTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.repo = self.root / "repo"
        (self.repo / "reproducibility").mkdir(parents=True)
        (self.repo / "submissions").mkdir()
        self.write_lock({"configs/benchmark/main.json": "c" * 64, LOCK_FILE: "e" * 64})
        self.result_root = self.root / "results"
        self.machine_root = self.result_root / "machine-a"
        write_host_profile(self.machine_root / "host_profile.json", "machine-a")
        personal = f"{Path.home()}/scratch on {socket.gethostname()}"
        for pillar in package.PILLARS:
            run_dir = self.machine_root / pillar
            _ledger(
                run_dir,
                [
                    {
                        "task_status": "measured",
                        "adapter": "fake",
                        "workload": "group_texture",
                        "endpoint_contract_sha256": "c" * 64,
                        "duration_median_sec": 1.0,
                        "cpu_time_median_sec": 0.5,
                        "image_path": str(run_dir / "inputs" / "image.nii.gz"),
                        "adapter_stderr": personal,
                    }
                ]
                * 2,
            )
            (run_dir / "run_spec.json").write_text(
                json.dumps({"run_id": pillar, "dataset_dir": personal}),
                encoding="utf-8",
            )
        report = self.machine_root / "compliance" / "ibsi1" / "report"
        report.mkdir(parents=True)
        (report / "compliance_summary.csv").write_text("adapter,passed\nmirp,169\n")
        environment = self.root / "env"
        environment.mkdir()
        self.environment_record = environment / "environment.json"
        self.environment_record.write_text(
            json.dumps(
                {
                    "python_executable": f"{Path.home()}/bin/python",
                    "environment_lock": ENVIRONMENT_LOCK,
                    "freeze_sha256": "d" * 64,
                }
            ),
            encoding="utf-8",
        )
        for patcher in (
            mock.patch.object(package, "REPO", self.repo),
            mock.patch.object(
                package,
                "load_runtime_profiles",
                return_value={"fake": SimpleNamespace()},
            ),
            mock.patch.object(package, "env_dir_for_profile", return_value=environment),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_lock(self, files: dict[str, str]) -> None:
        lock = self.repo / "reproducibility" / "release-lock.json"
        lock.write_text(
            json.dumps(
                {
                    "files": files,
                    "workspace": {"scheduled_tasks": dict.fromkeys(package.PILLARS, 2)},
                }
            ),
            encoding="utf-8",
        )
        digest = hashlib.sha256(lock.read_bytes()).hexdigest()
        (self.repo / "submissions" / "accepted_releases.json").write_text(
            json.dumps({"release_lock_sha256": [digest]}), encoding="utf-8"
        )

    def test_a_package_is_complete_consistent_and_free_of_personal_data(self) -> None:
        folder = package.build_package(self.machine_root, self.result_root)

        self.assertEqual(folder.parent.name, "machine-a")
        self.assertEqual(validate.validate(self.repo, folder), [])
        text = "".join(
            (
                gzip.decompress(path.read_bytes())
                if path.suffix == ".gz"
                else path.read_bytes()
            ).decode()
            for path in folder.rglob("*")
            if path.is_file()
        )
        self.assertNotIn(str(Path.home()), text)
        self.assertNotIn(socket.gethostname(), text)
        self.assertIn("{RESULT_ROOT}", text)
        self.assertFalse((folder / "pillar1_morphology" / "benchmark.sqlite3").exists())

    def test_the_check_finds_a_changed_byte_an_extra_file_and_a_personal_path(
        self,
    ) -> None:
        folder = package.build_package(self.machine_root, self.result_root)
        (folder / "extra.txt").write_text("/Users/someone/notes\n", encoding="utf-8")
        host = folder / "host_profile.json"
        host.write_bytes(host.read_bytes() + b" ")

        problems = "\n".join(validate.validate(self.repo, folder))
        self.assertIn("SHA256SUMS does not list exactly the files", problems)
        self.assertIn("checksum mismatch: host_profile.json", problems)
        self.assertIn("personal data '/Users/someone'", problems)

    def test_the_check_needs_main_run_records_and_locked_environments(self) -> None:
        self.write_lock({"configs/benchmark/main.json": "0" * 64, LOCK_FILE: "e" * 64})
        self.environment_record.write_text(
            json.dumps(
                {"environment_lock": ENVIRONMENT_LOCK, "freeze_sha256": "1" * 64}
            ),
            encoding="utf-8",
        )
        folder = package.build_package(self.machine_root, self.result_root)

        problems = "\n".join(validate.validate(self.repo, folder))
        self.assertIn("pillar1_morphology: 2 tasks are not main-run records", problems)
        self.assertIn("environment/fake.json: it differs from its lock", problems)

    def test_an_unfinished_run_is_never_packaged(self) -> None:
        with closing(
            sqlite3.connect(
                self.machine_root / "pillar2_whole_anatomy" / "benchmark.sqlite3"
            )
        ) as database:
            database.execute(
                "UPDATE metadata SET value = 'interrupted' WHERE key = 'run_status'"
            )
            database.commit()
        with self.assertRaisesRegex(package.PackageError, "not complete"):
            package.build_package(self.machine_root, self.result_root)

    def edit_host_profile(self, **changes) -> None:
        host = self.machine_root / "host_profile.json"
        profile = json.loads(host.read_text(encoding="utf-8"))
        profile.update(changes)
        host.write_text(json.dumps(profile), encoding="utf-8")

    def set_times(self, times: list[tuple[float, float]]) -> None:
        """Give the tasks of each pillar these (wall, CPU) medians, in order."""

        for pillar in package.PILLARS:
            ledger = self.machine_root / pillar / "benchmark.sqlite3"
            with closing(sqlite3.connect(ledger)) as database:
                for ordinal, (wall, cpu) in enumerate(times):
                    (text,) = database.execute(
                        "SELECT record_json FROM tasks WHERE ordinal = ?", (ordinal,)
                    ).fetchone()
                    record = json.loads(text)
                    record["duration_median_sec"] = wall
                    record["cpu_time_median_sec"] = cpu
                    database.execute(
                        "UPDATE tasks SET record_json = ? WHERE ordinal = ?",
                        (json.dumps(record), ordinal),
                    )
                database.commit()

    def long_package(self) -> tuple[Path, str]:
        """Build a package whose longest file path passes 260 characters.

        The machine ID repeats below the result folder. Windows refuses such a
        path unless long paths are switched on.
        """

        self.edit_host_profile(machine_id="m" * 64)
        report = (
            self.machine_root / "compliance" / "ibsi2-phase2-native-default" / "report"
        )
        report.mkdir(parents=True)
        table = "t" * 100 + ".csv"
        (report / table).write_text("adapter,passed\nmirp,1\n", encoding="utf-8")
        folder = package.build_package(self.machine_root, self.result_root)
        self.addCleanup(shutil.rmtree, validate.extended_path(folder), True)
        return folder, f"compliance/ibsi2-phase2-native-default/{table}.gz"

    def test_a_package_path_may_pass_260_characters(self) -> None:
        folder, longest = self.long_package()

        self.assertGreater(len(str(folder / longest)), 260)
        self.assertEqual(validate.validate(self.repo, folder), [])

    def test_the_submit_stage_sends_a_package_with_long_paths(self) -> None:
        folder, longest = self.long_package()
        clones: list[Path] = []
        clone_flags: list[str] = []
        staged: list[bool] = []

        def gh(*arguments: str) -> str:
            if arguments[:2] == ("api", "user"):
                return "owner"
            if arguments[:2] == ("repo", "clone"):
                clones.append(Path(arguments[3]))
                # The repository holds the packages of other machines.
                other = clones[0] / "submissions" / ("o" * 64) / folder.name / longest
                validate.extended_path(other).parent.mkdir(parents=True)
                validate.extended_path(other).write_bytes(b"")
                clone_flags.extend(arguments[5:])
                return ""
            if arguments[:2] == ("pr", "create"):
                return "https://github.com/owner/benchmark/pull/9"
            raise AssertionError(arguments)

        def git(*arguments: str, cwd: Path) -> None:
            if arguments[0] == "add":
                copy = cwd / "submissions" / folder.parent.name / folder.name
                staged.append(validate.extended_path(copy / longest).is_file())

        with (
            mock.patch.object(submit, "repository", return_value="owner/benchmark"),
            mock.patch.object(submit.shutil, "which", return_value="gh"),
            mock.patch.object(
                submit.subprocess, "run", return_value=SimpleNamespace(returncode=0)
            ),
            mock.patch.object(submit, "_gh", side_effect=gh),
            mock.patch.object(submit, "_git", side_effect=git),
        ):
            url = submit.submit(folder)

        self.assertEqual(url, "https://github.com/owner/benchmark/pull/9")
        self.assertEqual(staged, [True])
        self.assertIn("core.longpaths=true", clone_flags)
        # On Windows, a file left in the clone with a long path makes the
        # temporary folder fail to delete itself, and the call above raises.
        self.assertFalse(clones[0].parent.exists())

    def test_the_time_check_allows_for_the_cpu_clock_of_windows(self) -> None:
        # Windows counts CPU time in ticks of 1/64 s, so a call of 0.1 ms can
        # show one tick. The second task has more CPU time than 16 cores give.
        hardware = json.loads(
            (self.machine_root / "host_profile.json").read_text(encoding="utf-8")
        )["expected_hardware"]
        self.edit_host_profile(expected_hardware={**hardware, "cpu_count_logical": 16})
        self.set_times([(0.0001, 1 / 64), (1.0, 1000.0)])

        problems = {}
        for platform_key in ("Windows-AMD64", "Linux-x86_64"):
            with mock.patch.object(
                package, "native_platform_key", return_value=platform_key
            ):
                folder = package.build_package(self.machine_root, self.result_root)
            problems[platform_key] = "\n".join(validate.validate(self.repo, folder))
            shutil.rmtree(folder)

        windows, linux = problems["Windows-AMD64"], problems["Linux-x86_64"]
        self.assertNotIn("task task-0 has implausible times", windows)
        self.assertIn("task task-1 has implausible times", windows)
        self.assertIn("task task-0 has implausible times", linux)

    def test_build_machine_paths_are_not_personal_data(self) -> None:
        # Wheels built on GitHub's machines keep these paths in their metadata.
        build_paths = {
            "windows": "C:\\Users\\runneradmin\\AppData\\Local\\Temp\\cibw-run\\python.exe",
            "windows_posix": "C:/Users/runneradmin/AppData/Local/Temp/cibw-run/build",
            "macos": "/Users/runner/work/numpy/numpy/.openblas",
            "linux": "/home/runner/work/scipy/scipy/build",
        }
        for pillar in package.PILLARS:
            (self.machine_root / pillar / "run_spec.json").write_text(
                json.dumps({"run_id": pillar, "build": build_paths}), encoding="utf-8"
            )
        folder = package.build_package(self.machine_root, self.result_root)
        self.assertEqual(validate.validate(self.repo, folder), [])

        (folder / "extra.txt").write_text("C:\\Users\\alice\\data\n", encoding="utf-8")
        problems = "\n".join(validate.validate(self.repo, folder))
        self.assertRegex(problems, r"extra\.txt: personal data 'C:.+alice'")

    def test_a_file_error_stops_the_package_with_its_message(self) -> None:
        self.environment_record.unlink()

        with self.assertRaisesRegex(package.PackageError, "could not be built"):
            package.build_package(self.machine_root, self.result_root)
        submissions = self.machine_root / "submissions" / "machine-a"
        self.assertEqual(list(submissions.iterdir()), [])


class PictologicsOnlyPackageTests(unittest.TestCase):
    """A Pictologics-only package holds one library's tasks and environment."""

    LOCKS = {
        name: f"reproducibility/environment-locks/{native_platform_key().lower()}/"
        f"{name}.txt"
        for name in ("pictologics", "mirp")
    }

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.repo = self.root / "repo"
        (self.repo / "reproducibility").mkdir(parents=True)
        (self.repo / "submissions").mkdir()
        files = {
            "configs/benchmark/main.json": "c" * 64,
            "configs/adapters/pictologics.yaml": "1" * 64,
            "configs/adapters/mirp.yaml": "2" * 64,
            **{path: "e" * 64 for path in self.LOCKS.values()},
        }
        lock = self.repo / "reproducibility" / "release-lock.json"
        # Two libraries with two tasks each in every pillar.
        lock.write_text(
            json.dumps(
                {
                    "files": files,
                    "workspace": {"scheduled_tasks": dict.fromkeys(package.PILLARS, 4)},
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
        for name, path in self.LOCKS.items():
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
        self, adapters: tuple[str, str], *, run: str = "main_pictologics"
    ) -> Path:
        machine_root = self.result_root / "machine-a"
        write_host_profile(machine_root / "host_profile.json", "machine-a")
        for pillar in package.PILLARS:
            _ledger(
                machine_root / pillar,
                [
                    {
                        "task_status": "measured",
                        "adapter": adapter,
                        "workload": "group_texture",
                        "endpoint_contract_sha256": "c" * 64,
                        "run_id": f"{pillar}_{run}",
                        "duration_median_sec": 1.0,
                        "cpu_time_median_sec": 0.5,
                    }
                    for adapter in adapters
                ],
            )
            (machine_root / pillar / "run_spec.json").write_text("{}", encoding="utf-8")
        return machine_root

    def test_a_pictologics_only_package_passes_its_check(self) -> None:
        machine_root = self.run_folder(("pictologics", "pictologics"))
        folder = package.build_package(
            machine_root, self.result_root, scope="pictologics"
        )

        self.assertRegex(folder.name, r"^\d{4}-\d{2}-\d{2}-pictologics$")
        self.assertEqual(validate.validate(self.repo, folder), [])
        self.assertEqual(
            sorted(path.name for path in (folder / "environment").iterdir()),
            ["pictologics.json"],
        )
        summary = json.loads((folder / "submission.json").read_text("utf-8"))
        self.assertEqual(summary["scope"], "pictologics")

    def test_the_check_finds_another_library_and_a_wrong_folder_name(self) -> None:
        machine_root = self.run_folder(("pictologics", "mirp"))
        folder = package.build_package(
            machine_root, self.result_root, scope="pictologics"
        )
        problems = "\n".join(validate.validate(self.repo, folder))
        self.assertIn("pillar1_morphology: 1 tasks are not pictologics tasks", problems)

        renamed = folder.rename(folder.with_name(folder.name[:10]))
        problems = "\n".join(validate.validate(self.repo, renamed))
        self.assertIn("the folder name and the scope", problems)

    def test_full_run_records_cannot_pass_as_a_pictologics_only_run(self) -> None:
        # The Pictologics tasks of a full run, filtered and relabelled.
        machine_root = self.run_folder(("pictologics", "pictologics"), run="main")
        folder = package.build_package(
            machine_root, self.result_root, scope="pictologics"
        )
        problems = "\n".join(validate.validate(self.repo, folder))
        self.assertIn(
            "pillar1_morphology: the run IDs of 2 tasks do not fit the scope", problems
        )

    def test_an_unknown_scope_is_a_problem_not_a_crash(self) -> None:
        machine_root = self.run_folder(("pictologics", "pictologics"))
        folder = package.build_package(
            machine_root, self.result_root, scope="pictologics"
        )
        summary = folder / "submission.json"
        summary.write_text(
            json.dumps({**json.loads(summary.read_text("utf-8")), "scope": ["x"]}),
            encoding="utf-8",
        )
        problems = "\n".join(validate.validate(self.repo, folder))
        self.assertIn("unknown scope ['x']", problems)

    def test_a_full_run_package_must_hold_every_task(self) -> None:
        machine_root = self.run_folder(("pictologics", "pictologics"))
        folder = package.build_package(machine_root, self.result_root)

        problems = "\n".join(validate.validate(self.repo, folder))
        self.assertIn("pillar1_morphology: 2 tasks; the release schedules 4", problems)

    @contextlib.contextmanager
    def github(self, login: str = "someone"):
        """Stand in for gh and git, and record what the send asks of them."""

        calls: dict = {"gh": [], "git": [], "copied": []}

        def gh(*arguments: str) -> str:
            calls["gh"].append(arguments)
            if arguments[:2] == ("api", "user"):
                return login
            if arguments[:2] == ("pr", "create"):
                return "https://github.com/owner/benchmark/pull/7"
            return ""

        def git(*arguments: str, cwd: Path) -> None:
            calls["git"].append(arguments)
            if arguments[0] == "add":
                calls["copied"] = sorted(
                    path.relative_to(cwd).as_posix()
                    for path in (cwd / "submissions").rglob("submission.json")
                )

        with (
            mock.patch.object(submit, "repository", return_value="owner/benchmark"),
            mock.patch.object(submit.shutil, "which", return_value="gh"),
            mock.patch.object(
                submit.subprocess, "run", return_value=SimpleNamespace(returncode=0)
            ),
            mock.patch.object(submit, "_gh", side_effect=gh),
            mock.patch.object(submit, "_git", side_effect=git),
        ):
            yield calls

    def test_a_pictologics_only_package_is_sent_to_its_own_folder_and_branch(
        self,
    ) -> None:
        machine_root = self.run_folder(("pictologics", "pictologics"))
        folder = package.build_package(
            machine_root, self.result_root, scope="pictologics"
        )
        date = folder.name[:10]

        with self.github() as calls:
            url = submit.submit(folder)

        self.assertEqual(url, "https://github.com/owner/benchmark/pull/7")
        self.assertIn(("repo", "fork", "owner/benchmark", "--clone=false"), calls["gh"])
        self.assertIn(
            ("checkout", "-b", f"results-machine-a-{date}-pictologics"), calls["git"]
        )
        self.assertEqual(
            calls["copied"],
            [f"submissions/machine-a/{date}-pictologics/submission.json"],
        )
        self.assertIn(
            ("commit", "-m", "Add Pictologics-only benchmark results from machine-a"),
            calls["git"],
        )
        (create,) = [call for call in calls["gh"] if call[:2] == ("pr", "create")]
        self.assertEqual(
            create[create.index("--title") + 1],
            f"Pictologics-only benchmark results from machine-a ({date})",
        )

    def test_the_runner_packages_checks_and_sends_a_pictologics_only_run(
        self,
    ) -> None:
        self.run_folder(("pictologics", "pictologics"))
        context = stages.Context(
            result_root=self.result_root,
            machine_id="machine-a",
            quick=False,
            screens=False,
            yes=True,
            submit=True,
            pictologics_only=True,
        )

        with mock.patch.object(stages, "REPO", self.repo):
            stages.package(context)
            with self.github() as calls:
                stages.submission(context)

        (folder,) = (
            self.result_root / "machine-a" / "submissions" / "machine-a"
        ).iterdir()
        self.assertRegex(folder.name, r"^\d{4}-\d{2}-\d{2}-pictologics$")
        self.assertEqual(
            context.notes,
            [
                f"Result package: {folder}",
                "Pull request: https://github.com/owner/benchmark/pull/7",
            ],
        )
        self.assertEqual(
            calls["copied"],
            [f"submissions/machine-a/{folder.name}/submission.json"],
        )

    def test_the_submission_check_takes_both_kinds_of_package_folder(self) -> None:
        # The check lets a pull request change only package folders.
        workflow = (ROOT / ".github" / "workflows" / "submission.yml").read_text(
            encoding="utf-8"
        )
        allowed = re.compile(re.search(r"grep -Ev '([^']+)'", workflow).group(1))
        for scope in package.SCOPES:
            name = package.package_name("2026-12-08", scope)
            self.assertRegex(name, validate.FOLDER)
            path = f"submissions/machine-a/{name}/submission.json"
            self.assertIsNotNone(allowed.match(path), path)
        for path in (
            "README.md",
            "submissions/machine-a/2026-12-08-mirp/submission.json",
            "submissions/machine-a/notes.txt",
        ):
            self.assertIsNone(allowed.match(path), path)

    def test_the_submission_check_runs_the_validator_alone(self) -> None:
        # GitHub runs validate.py from the main branch, with only the standard
        # library: python -I bench/submission/validate.py <repo> <package>.
        machine_root = self.run_folder(("pictologics", "pictologics"))
        folder = package.build_package(
            machine_root, self.result_root, scope="pictologics"
        )
        script = ROOT / "bench" / "submission" / "validate.py"
        result = subprocess.run(
            [sys.executable, "-I", str(script), str(self.repo), str(folder)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("The package is complete and consistent.", result.stdout)


if __name__ == "__main__":
    unittest.main()
