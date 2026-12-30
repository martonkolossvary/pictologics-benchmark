"""The stages of one complete benchmark reproduction, in their run order."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import psutil

from bench import morphology_split, release_lock
from bench.benchmark_ledger import atomic_write_json
from bench.env import native_platform_key

REPO = Path(__file__).resolve().parents[2]
PYTHON = sys.executable
WORKSPACE = REPO / "data" / "benchmark"
PILLARS = ("pillar1_morphology", "pillar2_whole_anatomy", "pillar3_ibsi2_phase3")
SUPPORTED_PLATFORMS = ("Darwin-arm64", "Linux-x86_64", "Windows-AMD64")
# The oldest macOS and glibc for which every locked package has a wheel, for
# the full run and for the Pictologics-only run (docs/platforms.md).
MINIMUM_VERSIONS = {
    "Darwin": ("macOS", {False: (13, 0), True: (12, 0)}),
    "Linux": ("glibc", {False: (2, 28), True: (2, 27)}),
}
# The longest file of a run, below its folder: a staged input copy of pillar 3.
# The launcher checks the same path against its Windows budget.
LONGEST_RESULT_FILE = Path(
    "pillar3_ibsi2_phase3", "inputs", "ff", "f" * 64, "STS_051_pet_ivh_fbn1000.nii.gz"
)
GIB = 1024**3
# A Pictologics-only run times this one library on the tasks of the full run,
# to compare hardware.  Its default result folder differs from the full run's,
# and is shorter, so that its paths stay within the Windows path budget.
PICTOLOGICS = "pictologics"
RESULT_FOLDERS = {
    False: "pictologics-benchmark-results",
    True: "pictologics-only-results",
}
# Names the kind of run of a machine folder, so that a full run and a
# Pictologics-only run never share one.
RUN_KIND_FILE = "run_kind.json"
# On Linux, numpy's AVX-512 math routines round some results differently, and
# the synthetic images then miss the release checksums.  The workspace build
# turns them off; the timed adapter processes keep them.
NUMPY_AVX512_OFF = (
    "AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL "
    "AVX512_ICL AVX512_SPR"
)


class StageError(RuntimeError):
    """A stage cannot finish; the message says what the operator must do."""


@dataclass
class Context:
    result_root: Path
    machine_id: str
    quick: bool
    screens: bool
    yes: bool
    host_profile: Path | None = None
    submit: bool | None = None
    pictologics_only: bool = False
    # The morphology group of three libraries, with OMBB and MVEE timers.
    morphology_split: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def machine_root(self) -> Path:
        return self.result_root / self.machine_id

    @property
    def compliance_root(self) -> Path:
        return self.machine_root / "compliance"

    @property
    def run_root(self) -> Path:
        return self.machine_root / "quick" if self.quick else self.machine_root

    @property
    def run_kind(self) -> str:
        if self.morphology_split:
            return morphology_split.RUN_KIND
        return "pictologics_only" if self.pictologics_only else "full"

    @property
    def scope(self) -> str:
        """The scope of the result package: ``all``, ``pictologics`` or the split."""
        if self.morphology_split:
            return morphology_split.SCOPE
        return PICTOLOGICS if self.pictologics_only else "all"

    @property
    def adapter_arguments(self) -> tuple[str, ...]:
        """The ``--adapters`` option for the conformance commands of this run."""
        return ("--adapters", PICTOLOGICS) if self.pictologics_only else ()


def run(command: list[str], *, step: str, **options: Any) -> None:
    print(f"\n$ {' '.join(command)}", flush=True)
    code = subprocess.run(command, cwd=REPO, **options).returncode
    if code != 0:
        raise StageError(f"{step} failed with exit code {code}")


def bench(*arguments: str, step: str, **options: Any) -> None:
    run([PYTHON, "-m", "bench.cli", *arguments], step=step, **options)


def address_space_cap(limit: int) -> Callable[[], None]:
    """Make a child process fail with MemoryError above ``limit`` bytes."""
    import resource

    return lambda: resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def _release_digest(context: Context) -> str:
    lock = REPO / "reproducibility" / "release-lock.json"
    content = lock.read_bytes() if lock.is_file() else b"no-release-lock"
    mode = b"quick" if context.quick else b"main"
    if context.pictologics_only:
        mode = b"pictologics-" + mode
    if context.morphology_split:
        mode = b"morphology-split-" + mode
    return hashlib.sha256(content + mode).hexdigest()


def recorded_run_kind(machine_root: Path, context: Context) -> str | None:
    """The kind of run that a machine folder holds, or None for a new folder.

    ``run_kind.json`` names it.  Without the file, the stage records tell a
    Pictologics-only run by its digests; other run files mean a full run from
    before ``run_kind.json``.
    """

    path = machine_root / RUN_KIND_FILE
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8")).get("run_kind")
    markers = machine_root / "reproduce_stages.json"
    if markers.is_file():
        records = json.loads(markers.read_text(encoding="utf-8"))
        digests = {
            record.get("digest")
            for record in records.values()
            if isinstance(record, dict)
        }
        pictologics = {
            _release_digest(
                replace(
                    context, pictologics_only=True, morphology_split=False, quick=quick
                )
            )
            for quick in (False, True)
        }
        return "pictologics_only" if digests & pictologics else "full"
    if any((machine_root / name).exists() for name in ("host_profile.json", *PILLARS)):
        return "full"
    return None


def claim_machine_folder(context: Context) -> None:
    """Refuse a machine folder that holds the other kind of run; else claim it.

    A full run and a Pictologics-only run would share the pillar ledgers, the
    host profile and the stage records of one machine folder.
    """

    recorded = recorded_run_kind(context.machine_root, context)
    path = context.machine_root / RUN_KIND_FILE
    if recorded not in (None, context.run_kind):
        kind = recorded.replace("_", "-")
        raise StageError(
            f"{context.machine_root} holds a {kind} run. Use another result "
            "folder for this kind of run."
        )
    if recorded is None:
        atomic_write_json(path, {"run_kind": context.run_kind})


class Markers:
    """Stage completion records of one machine, bound to the release lock."""

    def __init__(self, context: Context):
        self.path = context.machine_root / "reproduce_stages.json"
        self.digest = _release_digest(context)
        self.records = (
            json.loads(self.path.read_text(encoding="utf-8"))
            if self.path.is_file()
            else {}
        )

    def done(self, stage: str) -> bool:
        record = self.records.get(stage)
        return bool(record) and record.get("digest") == self.digest

    def mark(self, stage: str) -> None:
        self.records[stage] = {
            "digest": self.digest,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        atomic_write_json(self.path, self.records)


# ---------------------------------------------------------------- stages


def _compiler_problems(system: str) -> list[str]:
    if system == "Darwin":
        xcode = subprocess.run(["xcode-select", "-p"], capture_output=True)
        if xcode.returncode != 0:
            return ["install the compiler: xcode-select --install"]
    elif system == "Linux" and not (shutil.which("cc") or shutil.which("gcc")):
        return ["install a C compiler, for example: sudo apt install build-essential"]
    elif system == "Windows":
        vswhere = (
            Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer")
            / "vswhere.exe"
        )
        found = (
            vswhere.is_file()
            and subprocess.run(
                [
                    str(vswhere),
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        if not found:
            return [
                "install the Microsoft C++ Build Tools (Desktop development with C++)"
            ]
    return []


def _system_version(system: str) -> tuple[int, int] | None:
    """The macOS version, or the glibc version on Linux; None when unknown."""

    if system == "Darwin":
        text = platform.mac_ver()[0]
    elif system == "Linux":
        library, text = platform.libc_ver()
        if library != "glibc":
            return None
    else:
        return None
    try:
        parts = [int(part) for part in text.split(".")[:2]]
    except ValueError:
        return None
    major, minor = (parts + [0])[:2]
    return major, minor


def _version_problems(system: str, pictologics_only: bool) -> list[str]:
    """An older system would build packages from source, and fail midway."""

    if system not in MINIMUM_VERSIONS:
        return []
    name, minimums = MINIMUM_VERSIONS[system]
    minimum, found = minimums[pictologics_only], _system_version(system)
    if found is None or found >= minimum:
        return []
    return [
        f"this computer has {name} {found[0]}.{found[1]}; this run needs "
        f"{name} {minimum[0]}.{minimum[1]} or later"
    ]


def _arial_hint(system: str) -> str:
    if system == "Linux":
        return (
            "install the Arial font, for example: "
            "sudo apt install ttf-mscorefonts-installer"
        )
    return "install the Arial font"


def _font_problems(system: str) -> list[str]:
    """The conformance reports and the run reports draw figures, in Arial."""

    from bench.figures.style import require_font

    try:
        require_font()
    except RuntimeError:
        return [_arial_hint(system)]
    return []


def longest_result_path(run_folder: Path) -> int:
    """The length of the longest result path in the folder of a run.

    For the machine folder, this is the launcher's own estimate.
    """

    return len(str(run_folder.expanduser().resolve() / LONGEST_RESULT_FILE))


def run_folders(context: Context) -> list[Path]:
    """The folders that the launcher fills in this run.

    The launcher estimates the paths of the machine folder only, but a quick
    run writes to quick/ below it, and the screens to screen/ and
    screen_one_library_thread/.
    """

    folders = [context.run_root]
    if context.screens:
        folders += [
            context.machine_root / "screen",
            context.machine_root / "screen_one_library_thread",
        ]
    return folders


def _path_problems(context: Context, system: str) -> list[str]:
    """On Windows, the longest result path must fit the launcher's budget.

    The launcher checks it only when it starts, an hour into the run, and only
    in the machine folder; this check finds a long result folder or machine
    ID at the start, in every folder of the run.
    """

    from scripts.launch_benchmark import WINDOWS_PATH_BUDGET

    if system != "Windows":
        return []
    length = max(longest_result_path(folder) for folder in run_folders(context))
    if length <= WINDOWS_PATH_BUDGET:
        return []
    return [
        f"the longest result path would have {length} characters; Windows allows "
        f"{WINDOWS_PATH_BUDGET} for this benchmark. Delete "
        f"{REPO / '.reproduce' / 'settings.json'}, then run the command again "
        "and choose a shorter result folder or machine ID"
    ]


def prerequisites(context: Context) -> None:
    from scripts.launch_benchmark import _known_sync_root

    problems = []
    key = native_platform_key()
    if key not in SUPPORTED_PLATFORMS:
        problems.append(
            f"this platform ({key}) is not supported; use macOS on Apple Silicon, "
            "Linux x86_64 or Windows x86_64"
        )
    if not shutil.which("git"):
        problems.append("install git")
    system = platform.system()
    # Only PyRadiomics builds from source code; the other libraries install
    # from wheels.
    if not (context.pictologics_only or context.morphology_split):
        problems += _compiler_problems(system)
    problems += _version_problems(system, context.pictologics_only)
    # The split run skips every stage that draws a figure.
    if not context.morphology_split:
        problems += _font_problems(system)
    problems += _path_problems(context, system)
    if system == "Windows" and len(str(REPO)) > 80:
        problems.append(
            f"move this folder to a shorter path (at most 80 characters): {REPO}"
        )
    for label, path, need in (
        ("repository", REPO, 6 if context.pictologics_only else 10),
        ("result folder", context.result_root, 3 if context.quick else 8),
    ):
        if _known_sync_root(path):
            problems.append(
                f"the {label} {path} is in a cloud-sync folder; use a local folder"
            )
        existing = path
        while not existing.exists():
            existing = existing.parent
        free = shutil.disk_usage(existing).free / GIB
        if free < need:
            problems.append(
                f"the {label} needs {need} GiB free disk space; {free:.1f} GiB is free"
            )
    if problems:
        raise StageError("Fix these first:\n  - " + "\n  - ".join(problems))
    claim_machine_folder(context)


def release_check(context: Context) -> None:
    try:
        release_lock.verify()
    except release_lock.ReleaseLockError as exc:
        raise StageError(str(exc)) from exc


def inputs(context: Context) -> None:
    script = "scripts/bootstrap_reproducibility_inputs.py"
    run([PYTHON, script], step="input download")
    run([PYTHON, script, "--verify-only"], step="input check")


def references(context: Context) -> None:
    bench(
        "compliance", "import-ibsi1",
        "--workbook", "data/downloads/IBSI-1-submission-table.xlsx",
        "--output-dir", "data/ibsi1/references",
        step="IBSI 1 reference import",
    )  # fmt: skip
    bench(
        "compliance", "validate-ibsi2-phase1",
        "--reference-dir", "data/ibsi2/references/phase1/maps",
        "--manifest-out", "data/ibsi2/references/phase1/reference_manifest.json",
        step="IBSI 2 Phase 1 reference check",
    )  # fmt: skip
    bench(
        "compliance", "import-ibsi2-phase2",
        "--csv", "data/ibsi2/references/phase2/source/reference_values.csv",
        "--output-dir", "data/ibsi2/references/phase2",
        step="IBSI 2 Phase 2 reference import",
    )  # fmt: skip


def environments(context: Context) -> None:
    from bench import env

    every = env.load_runtime_profiles()
    profiles = every
    if context.pictologics_only:
        profiles = {PICTOLOGICS: every[PICTOLOGICS]}
    if context.morphology_split:
        profiles = {name: every[name] for name in morphology_split.ADAPTERS}
    for name, profile in profiles.items():
        try:
            env.create_profile(profile)
        except Exception as exc:  # noqa: BLE001 - a drifted env is rebuilt
            print(f"Rebuilding the {name} environment: {exc}")
            env.create_profile(profile, force=True)
    only = ("--profiles", *profiles) if len(profiles) < len(every) else ()
    bench("env", "verify", *only, step="environment check")


def workspace(context: Context) -> None:
    run(
        [
            PYTHON, "scripts/prepare_workspace.py",
            "--output-root", "data/benchmark",
            "--ibsi2-source", "data/ibsi2_validation",
            "--resume",
        ],
        step="workspace build",
        env=(
            {**os.environ, "NPY_DISABLE_CPU_FEATURES": NUMPY_AVX512_OFF}
            if platform.system() == "Linux"
            else None
        ),
    )  # fmt: skip
    try:
        release_lock.verify(workspace=True)
    except release_lock.ReleaseLockError as exc:
        raise StageError(str(exc)) from exc


def compliance(context: Context) -> bool:
    root = context.compliance_root
    candidates = root / "ibsi2-candidates"
    bench(
        "compliance", "run-ibsi1",
        "--image", "data/ibsi1/digital_phantom/image/phantom.nii.gz",
        "--mask", "data/ibsi1/digital_phantom/mask/mask.nii.gz",
        "--references", "data/ibsi1/references/ibsi1_references.csv",
        "--reference-manifest", "data/ibsi1/references/ibsi1_reference_manifest.json",
        "--output-dir", str(root / "ibsi1"),
        "--resume",
        *context.adapter_arguments,
        step="IBSI 1 conformance",
    )  # fmt: skip
    # IBSI 2 needs more memory than the timing run (MEDimage's Gabor filter
    # holds several 2.5 GiB arrays).  A failure here leaves the stage open and
    # lets the timing benchmark go on.  When memory runs out, Linux stops
    # processes without an error, and can stop the whole computer; the cap
    # makes the large allocation fail with MemoryError instead.
    memory_cap = (
        {"preexec_fn": address_space_cap(int(0.75 * psutil.virtual_memory().total))}
        if platform.system() == "Linux"
        else {}
    )
    try:
        bench(
            "compliance", "generate-ibsi2-candidates",
            "--output-dir", str(candidates),
            "--phases", "phase1,phase2",
            "--resume",
            *context.adapter_arguments,
            step="IBSI 2 candidate maps",
            **memory_cap,
        )  # fmt: skip
        # Exact native support first; then the separate class that runs a
        # filter with the package's own boundary or truncation.
        for suffix, label in (("", ""), ("_native_default", " (native default)")):
            folder = suffix.replace("_", "-")
            if not (root / f"ibsi2-phase1{folder}" / "report").is_dir():
                bench(
                    "compliance", "evaluate-ibsi2-phase1",
                    "--reference-manifest", "data/ibsi2/references/phase1/reference_manifest.json",
                    "--reference-dir", "data/ibsi2/references/phase1/maps",
                    "--candidate-manifest", str(candidates / f"ibsi2_phase1{suffix}_candidates.json"),
                    "--output-dir", str(root / f"ibsi2-phase1{folder}"),
                    *context.adapter_arguments,
                    step=f"IBSI 2 Phase 1 conformance{label}",
                )  # fmt: skip
            bench(
                "compliance", "run-ibsi2-phase2",
                "--candidate-manifest", str(candidates / f"ibsi2_phase2{suffix}_candidates.json"),
                "--references", "data/ibsi2/references/phase2/ibsi2_phase2_references.csv",
                "--reference-manifest",
                "data/ibsi2/references/phase2/ibsi2_phase2_reference_manifest.json",
                "--output-dir", str(root / f"ibsi2-phase2{folder}"),
                "--resume",
                *context.adapter_arguments,
                step=f"IBSI 2 Phase 2 conformance{label}",
            )  # fmt: skip
    except StageError as exc:
        context.notes.append(
            f"IBSI 2 conformance did not finish ({exc}). The next run tries again."
        )
        return False
    return True


def host_profile(context: Context) -> None:
    from bench.reproduce.host_profile import write_host_profile

    if context.host_profile is None:
        context.host_profile = write_host_profile(
            context.machine_root / "host_profile.json", context.machine_id
        )


def _launch(context: Context, *flags: str, step: str) -> None:
    # The Pictologics-only launcher reuses the release launcher's checks and
    # commands, and changes only the library list and the result folder.
    launcher = (
        ["-m", "bench.morphology_split.launch"]
        if context.morphology_split
        else ["-m", "bench.reproduce.pictologics_only"]
        if context.pictologics_only
        else ["scripts/launch_benchmark.py"]
    )
    command = [
        PYTHON, *launcher,
        "--workspace-root", "data/benchmark",
        "--result-root", str(context.result_root),
        "--host-profile", str(context.host_profile),
        "--execute", "--confirm", "CALCULATE",
        *flags,
    ]  # fmt: skip
    print(f"\n$ {' '.join(command)}", flush=True)
    code = subprocess.run(command, cwd=REPO).returncode
    if code == 0:
        return
    if code == 75:
        raise StageError(
            "The computer left its required power state (mains power, power saving "
            "off). Fix it, then run the same command again to resume."
        )
    if code in (130, 143, 129):
        raise StageError("Stopped. Run the same command again to resume.")
    raise StageError(f"{step} failed with exit code {code}")


def screens(context: Context) -> None:
    _launch(context, "--screen", step="feasibility screen")
    _launch(
        context, "--screen", "--one-library-thread", step="one-library-thread screen"
    )


def timing_run(context: Context) -> None:
    _launch(context, *(["--quick"] if context.quick else []), step="timing run")


def _not_in_package(context: Context, exc: StageError, what: str) -> bool:
    """Note a failed report or figure; only a quick run stops on it.

    The result package holds neither, so a full run still builds and sends it.
    """
    if context.quick:
        raise exc
    context.notes.append(
        f"The {what} failed ({exc}). The result package does not need them; "
        "the next run tries again."
    )
    return False


def reports(context: Context) -> bool:
    try:
        for pillar in PILLARS:
            folder = context.run_root / pillar
            bench(
                "report",
                "--input-dir", str(folder),
                "--output-dir", str(folder / "report"),
                step=f"{pillar} report",
            )  # fmt: skip
    except StageError as exc:
        return _not_in_package(context, exc, "reports")
    return True


def figures(context: Context) -> bool:
    from bench.figures.style import require_font

    try:
        require_font()
    except RuntimeError:
        # The first stage checks Arial; it can still go missing during a run.
        hint = _arial_hint(platform.system())
        context.notes.append(f"Figures skipped: Arial is missing ({hint}).")
        return False
    try:
        run(
            [
                PYTHON, "-m", "bench.figures.build",
                "--output-dir", str(context.run_root / "figures"),
                "--compliance-root", str(context.compliance_root),
                "--workspace-root", "data/benchmark",
                "--synthetic-size", "64" if context.quick else "128",
                "--runs", *(str(context.run_root / pillar) for pillar in PILLARS),
            ],
            step="figures",
        )  # fmt: skip
    except StageError as exc:
        return _not_in_package(context, exc, "figures")
    return True


def _latest_package(context: Context) -> Path | None:
    folders = sorted(
        (context.machine_root / "submissions" / context.machine_id).glob("*")
    )
    return folders[-1] if folders else None


def package(context: Context) -> None:
    from bench.submission.package import PackageError, build_package
    from bench.submission.validate import validate

    try:
        folder = _latest_package(context) or build_package(
            context.machine_root, context.result_root, scope=context.scope
        )
    except PackageError as exc:
        raise StageError(str(exc)) from exc
    problems = validate(REPO, folder)
    if problems:
        raise StageError(
            "The result package fails its check:\n  " + "\n  ".join(problems)
        )
    context.notes.append(f"Result package: {folder}")


def submission(context: Context) -> None:
    from bench.submission.submit import submit

    folder = _latest_package(context)
    if context.submit is None and not context.yes:
        answer = input("Send the results to the benchmark repository now? [y/N]: ")
        context.submit = answer.strip().lower() in {"y", "yes"}
    if not context.submit:
        context.notes.append(
            "To send the results later, run the same command with --submit."
        )
        return
    try:
        context.notes.append(f"Pull request: {submit(folder)}")
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        context.notes.append(str(exc))


@dataclass(frozen=True)
class Stage:
    name: str
    title: str
    # A stage that returns False did not finish its work and is not recorded.
    function: Callable[[Context], bool | None]
    # A recorded stage is skipped on the next run; the others always run.
    recorded: bool


STAGES = (
    Stage("prerequisites", "Check this computer", prerequisites, False),
    Stage("release", "Check the release files", release_check, False),
    Stage("inputs", "Download and check the public inputs", inputs, True),
    Stage("references", "Import the IBSI reference values", references, True),
    Stage("environments", "Build the library environments", environments, False),
    Stage("workspace", "Build and check the benchmark datasets", workspace, True),
    Stage("compliance", "Check IBSI conformance", compliance, True),
    Stage("host_profile", "Record this computer's hardware", host_profile, False),
    Stage("screens", "Run the feasibility screens", screens, True),
    Stage("timing", "Run the timing benchmark", timing_run, True),
    Stage("reports", "Write the reports", reports, True),
    Stage("figures", "Draw the figures", figures, True),
    Stage("package", "Build the result package", package, True),
    Stage("submit", "Send the results", submission, False),
)


SPLIT_SKIPPED = {"references", "compliance", "reports", "figures"}


def applies(stage: Stage, context: Context) -> bool:
    """Whether a stage belongs to the run of this context."""

    if stage.name == "screens":
        return context.screens
    # The split run times one group again; it has no new conformance result,
    # and the reports and the figures do not read its times.
    if stage.name in SPLIT_SKIPPED and context.morphology_split:
        return False
    if stage.name in {"package", "submit"}:
        return not context.quick
    # The figures compare the five libraries with each other.
    if stage.name == "figures":
        return not context.pictologics_only
    return True
