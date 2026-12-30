"""Check a submitted result package offline.

Usage: ``python -I bench/submission/validate.py REPO SUBMISSION_FOLDER``

The checks need only the standard library, so CI runs this file from the main
branch on the files of a pull request.  Hashes prove that a package is
complete and consistent; they do not prove that its timings are genuine.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

MACHINE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# <date> for a full run, <date>-pictologics for a Pictologics-only run and
# <date>-morphology-split for a morphology split run.
FOLDER = re.compile(r"^\d{4}-\d{2}-\d{2}(?:-(?P<scope>pictologics|morphology-split))?$")
SPLIT = "morphology-split"
SCOPES = {"all", "pictologics", SPLIT}
# The libraries of a package that does not hold all of them.
SCOPE_LIBRARIES = {
    "pictologics": {"pictologics"},
    SPLIT: {"pictologics", "mirp", "medimage"},
}
# The end of the run IDs of each scope.
RUN_ID_ENDS = {"all": "", "pictologics": "_pictologics", SPLIT: "_morphology_split"}
# The split run times one of the six groups of the release.
SPLIT_GROUP = "group_morphology"
TIMED_GROUPS = 6
SPLIT_PARTS = ("ombb", "mvee")
LIMIT_BYTES = 45 * 1024**2
STATUSES = {
    "measured",
    "unsupported",
    "timed_out_censored",
    "memory_exceeded_censored",
    "skipped_memory_preflight",
    "skipped_policy",
    "failed",
}
FORBIDDEN_KEYS = {"serial", "serial_number", "hardware_uuid", "hostname", "udid"}
# Personal paths.  Wheels built on GitHub's machines leave the build user's
# paths in their metadata: runner on macOS and Linux, runneradmin on Windows.
BUILD_USER = r"(?:runner|runneradmin)(?=[\\/])"
LEAKS = (
    re.compile(rf"/Users/(?!{BUILD_USER}|\{{)[^/\s\"']+"),
    re.compile(rf"/home/(?!{BUILD_USER}|\{{)[^/\s\"']+"),
    re.compile(rf"[A-Za-z]:\\\\?Users\\\\?(?!{BUILD_USER}|\{{)[^\\\s\"']+"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.-]*[A-Za-z]{2,}"),
)
# Windows counts process CPU time in clock ticks of up to 1/64 s, so a call
# shorter than a tick can show a whole tick for each busy thread.
WINDOWS_CPU_TICK_SEC = 1 / 64


def extended_path(path: Path) -> Path:
    r"""Return ``path`` in a form that Windows accepts beyond 260 characters.

    Unless long paths are switched on, Windows refuses a path of 260
    characters or more.  A package path repeats the machine ID below the
    result folder, so it can be that long.  The ``\\?\`` form has no such
    limit.  Other systems get the path unchanged.
    """

    if sys.platform != "win32":
        return path
    text = str(path.resolve())
    if text.startswith("\\\\?\\"):
        return Path(text)
    if text.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + text[2:])
    return Path("\\\\?\\" + text)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _text(path: Path) -> str:
    data = path.read_bytes()
    return (gzip.decompress(data) if path.suffix == ".gz" else data).decode("utf-8")


def _keys(value) -> set[str]:
    if isinstance(value, dict):
        return {str(key).casefold() for key in value} | {
            key for entry in value.values() for key in _keys(entry)
        }
    if isinstance(value, list):
        return {key for entry in value for key in _keys(entry)}
    return set()


def _split_fits(split, record: dict) -> bool:
    """Whether each timed call has OMBB and MVEE times inside its total time."""

    totals = record.get("duration_samples_sec") or []
    try:
        times = [split[f"{part}_samples_sec"] for part in SPLIT_PARTS]
        entries = [split[f"{part}_entries"] for part in SPLIT_PARTS]
    except (KeyError, TypeError):
        return False
    return (
        bool(totals)
        and all(len(values) == len(totals) for values in times + entries)
        and all(
            min(ombb, mvee) >= 0
            and ombb + mvee <= total * (1 + 1e-9)
            and min(ombb_entries, mvee_entries) >= 1
            for total, ombb, mvee, ombb_entries, mvee_entries in zip(
                totals, *times, *entries
            )
        )
    )


def validate(repo: Path, folder: Path) -> list[str]:
    problems: list[str] = []
    folder_name = FOLDER.match(folder.name)
    if not (MACHINE_ID.match(folder.parent.name) and folder_name):
        return [
            f"{folder} is not submissions/<machine-id>/<YYYY-MM-DD>, "
            "<YYYY-MM-DD>-pictologics or <YYYY-MM-DD>-morphology-split"
        ]
    folder = extended_path(folder)
    files = sorted(
        path.relative_to(folder).as_posix()
        for path in folder.rglob("*")
        if path.is_file()
    )
    total = sum((folder / name).stat().st_size for name in files)
    if total > LIMIT_BYTES:
        problems.append(f"the package is {total / 1024**2:.1f} MiB; the limit is 45")
    sums = {}
    for line in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        sums[name] = digest
    if set(sums) != set(files) - {"SHA256SUMS"}:
        problems.append("SHA256SUMS does not list exactly the files of the package")
    problems += [
        f"checksum mismatch: {name}"
        for name, digest in sums.items()
        if (folder / name).is_file() and _sha256(folder / name) != digest
    ]
    submission = json.loads((folder / "submission.json").read_text(encoding="utf-8"))
    if submission.get("schema_version") != 1:
        problems.append("submission.json has an unknown schema")
    if submission.get("machine_id") != folder.parent.name:
        problems.append("the machine ID differs from the folder name")
    # A package without a scope comes from a full run of the five libraries.
    scope = submission.get("scope", "all")
    if not isinstance(scope, str) or scope not in SCOPES:
        problems.append(f"submission.json has an unknown scope {scope!r}")
        scope = "unknown"
    if (folder_name["scope"] or "all") != scope:
        problems.append("the folder name and the scope in submission.json differ")
    accepted = json.loads(
        (repo / "submissions" / "accepted_releases.json").read_text(encoding="utf-8")
    )
    release = submission.get("release_lock_sha256")
    if release not in accepted["release_lock_sha256"]:
        problems.append("the package comes from a release that is not accepted")
    lock_path = repo / "reproducibility" / "release-lock.json"
    current = _sha256(lock_path) == release
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    main_contract = lock["files"]["configs/benchmark/main.json"]
    scheduled = lock["workspace"]["scheduled_tasks"]
    # The release schedules one task for each library, case, group and repeat.
    libraries = sum(
        path.startswith("configs/adapters/") and path.endswith(".yaml")
        for path in lock["files"]
    )
    if current and set(submission.get("pillars", {})) != set(scheduled):
        problems.append(f"the package must hold the pillars {sorted(scheduled)}")
    host = json.loads((folder / "host_profile.json").read_text(encoding="utf-8"))
    if _keys(host) & FORBIDDEN_KEYS:
        problems.append("the host profile holds a private field")
    if host.get("expected_hardware") != submission.get("hardware"):
        problems.append("the host profile and the submission disagree on the hardware")
    logical = int(submission.get("hardware", {}).get("cpu_count_logical") or 1)
    platform = str(submission.get("platform_key") or "").lower()
    tick = WINDOWS_CPU_TICK_SEC if platform.startswith("windows") else 0.0
    for pillar, summary in submission.get("pillars", {}).items():
        rows = [
            json.loads(line)
            for line in _text(folder / pillar / "tasks.jsonl.gz").splitlines()
            if line
        ]
        counts: dict[str, int] = {}
        foreign = 0
        other_library = 0
        other_run = 0
        other_group = 0
        bad_split = 0
        if len({row["task_id"] for row in rows}) != len(rows):
            problems.append(f"{pillar}: a task ID occurs more than once")
        for row in rows:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
            if row["status"] not in STATUSES:
                problems.append(f"{pillar}: unknown status {row['status']!r}")
            record = row["record"] or {}
            # Each record must name its task and come from the main contract.
            foreign += current and not (
                record.get("endpoint_contract_sha256") == main_contract
                and record.get("adapter")
                and record.get("workload")
            )
            other_library += (
                scope in SCOPE_LIBRARIES
                and record.get("adapter") not in SCOPE_LIBRARIES[scope]
            )
            # A Pictologics-only run names its runs <pillar>_main_pictologics,
            # and a split run <pillar>_main_morphology_split, so the records of
            # one kind of run cannot pass as another kind.
            run_id = str(record.get("run_id") or "")
            end = next(
                (end for end in RUN_ID_ENDS.values() if end and run_id.endswith(end)),
                "",
            )
            other_run += end != RUN_ID_ENDS.get(scope, "")
            other_group += scope == SPLIT and record.get("family") != SPLIT_GROUP
            if row["status"] != "measured":
                continue
            bad_split += scope == SPLIT and not _split_fits(row.get("split"), record)
            wall = float(record.get("duration_median_sec") or 0)
            cpu = float(record.get("cpu_time_median_sec") or 0)
            if not row["payload_sha256"] or record.get("task_status") != "measured":
                problems.append(
                    f"{pillar}: measured task {row['task_id']} is incomplete"
                )
            elif wall <= 0 or cpu > (wall + tick) * (logical + 1):
                problems.append(
                    f"{pillar}: task {row['task_id']} has implausible times"
                )
        if counts != summary.get("status_counts"):
            problems.append(
                f"{pillar}: the status counts disagree with submission.json"
            )
        if current and pillar in scheduled:
            expected = scheduled[pillar]
            if scope != "all":
                expected = scheduled[pillar] // libraries if libraries else -1
            if scope == SPLIT:
                expected = expected * len(SCOPE_LIBRARIES[SPLIT]) // TIMED_GROUPS
            if len(rows) != expected:
                problems.append(
                    f"{pillar}: {len(rows)} tasks; the release schedules {expected}"
                )
        if foreign:
            problems.append(f"{pillar}: {foreign} tasks are not main-run records")
        if other_library:
            problems.append(f"{pillar}: {other_library} tasks are not {scope} tasks")
        if other_run:
            problems.append(
                f"{pillar}: the run IDs of {other_run} tasks do not fit the scope {scope}"
            )
        if other_group:
            problems.append(f"{pillar}: {other_group} tasks are not morphology tasks")
        if bad_split:
            problems.append(
                f"{pillar}: {bad_split} measured tasks have no valid OMBB and MVEE times"
            )
        if summary.get("run_status") not in {"completed", "completed_with_failures"}:
            problems.append(f"{pillar}: the run is not complete")
    if current:
        # One environment record for each library lock of this platform, and
        # each environment must hold exactly its locked packages.
        expected = {
            path
            for path in lock["files"]
            if path.startswith(f"reproducibility/environment-locks/{platform}/")
            and (
                scope not in SCOPE_LIBRARIES
                or path.rsplit("/", 1)[-1][:-4] in SCOPE_LIBRARIES[scope]
            )
        }
        found = set()
        for path in sorted((folder / "environment").glob("*.json")):
            environment = json.loads(path.read_text(encoding="utf-8"))
            entry = environment.get("environment_lock") or {}
            found.add(entry.get("path"))
            locked = (lock["files"].get(entry.get("path")), entry.get("freeze_sha256"))
            if locked != (entry.get("sha256"), environment.get("freeze_sha256")):
                problems.append(f"environment/{path.name}: it differs from its lock")
        if not expected or found != expected:
            problems.append("the environment records differ from the release locks")
    for name in files:
        for pattern in LEAKS:
            match = pattern.search(_text(folder / name))
            if match:
                problems.append(f"{name}: personal data {match.group(0)!r}")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    problems = validate(Path(argv[0]).resolve(), Path(argv[1]).resolve())
    for problem in problems:
        print(f"FAIL {problem}")
    if not problems:
        print("The package is complete and consistent.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
