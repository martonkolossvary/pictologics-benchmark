"""Run the timing benchmark for Pictologics alone, to compare hardware.

``scripts/launch_benchmark.py`` belongs to the release lock and always times the
five libraries.  This launcher reuses its checks and builds the same controller
commands with it.  It then changes only what a one-library run must change: the
library list, the run ID and the progress counters.  Its disk check reserves
room for the Pictologics results only.  The controller, the contract, the
cases, the repeats, the time limit, the memory budget, the skip rules and the
folder layout stay those of the full run, so the Pictologics times of both
runs measure the same tasks.

Usage (the runner calls it): ``python -m bench.reproduce.pictologics_only
--result-root DIR --host-profile FILE [--quick] [--execute --confirm CALCULATE]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from bench.benchmark_ledger import sha256_file
from bench.reproduce.stages import PICTOLOGICS
from scripts import launch_benchmark as launcher

# The only options in which a Pictologics-only command differs from the
# command of the full run.
CHANGED_OPTIONS = (
    "--adapters",
    "--run-id",
    "--project-total-tasks",
    "--project-task-offset",
)


def _value(command: list[str], option: str) -> str:
    return command[command.index(option) + 1]


def _set(command: list[str], option: str, value: str) -> None:
    command[command.index(option) + 1] = value


def pictologics_workspace(workspace: dict[str, Any]) -> dict[str, Any]:
    """The workspace as the launcher's disk check sees a Pictologics-only run.

    The check reserves room for the result of every eligible task of the
    release.  This run computes only the Pictologics tasks: one for each case,
    supported feature group and repeat.
    """

    inventory = workspace["task_inventory"]
    eligible = (
        int(inventory["totals"]["case_count"])
        * len(inventory["supported_families_by_adapter"][PICTOLOGICS])
        * int(inventory["fresh_process_repeats"])
    )
    totals = {**inventory["totals"], "eligible_calculation_tasks": eligible}
    return {**workspace, "task_inventory": {**inventory, "totals": totals}}


def pictologics_commands(
    commands: list[list[str]], workspace: dict[str, Any]
) -> list[list[str]]:
    """Turn the release launcher's commands into Pictologics-only commands."""

    adapters = list(workspace["adapter_order"])
    if PICTOLOGICS not in adapters:
        raise ValueError("the workspace does not schedule Pictologics")
    if len(commands) != len(launcher.PILLARS):
        raise ValueError("expected one controller command for each pillar")
    count = len(adapters)
    result = []
    for (pillar, _), original in zip(launcher.PILLARS, commands):
        if _value(original, "--adapters").split(",") != adapters:
            raise ValueError(f"unexpected library list in the {pillar} command")
        command = list(original)
        _set(command, "--adapters", PICTOLOGICS)
        _set(command, "--run-id", f"{_value(original, '--run-id')}_{PICTOLOGICS}")
        # Every case, group and repeat has one task for each library.
        for option in ("--project-total-tasks", "--project-task-offset"):
            tasks = int(_value(original, option))
            if tasks % count:
                raise ValueError(f"{option} {tasks} is not a multiple of {count}")
            _set(command, option, str(tasks // count))
        result.append(command)
    return result


def launch(
    argv: list[str] | None,
    *,
    description: str | None,
    run_kind: str,
    adapters: list[str],
    workspace_for_disk_check: Callable[[dict[str, Any]], dict[str, Any]],
    commands_for_run: Callable[[list[list[str]], dict[str, Any]], list[list[str]]],
) -> int:
    """Launch a run that times a part of the release: its checks, then its commands."""

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--workspace-root", default="data/benchmark")
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--host-profile", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm")
    args = parser.parse_args(argv)
    if args.execute and args.confirm != "CALCULATE":
        parser.error("--execute requires --confirm CALCULATE")

    root = Path(args.workspace_root).expanduser().resolve()
    workspace = launcher._load_workspace(root)
    profile = launcher._load_host_profile(args.host_profile)
    payload = profile["payload"]
    machine_id = launcher._validate_machine_id(str(payload["machine_id"]))
    result_root = Path(args.result_root).expanduser().resolve()
    preflight = launcher._result_preflight(
        root,
        workspace_for_disk_check(workspace),
        result_root=result_root,
        machine_id=machine_id,
        allow_synced_results=False,
        host_profile=profile,
    )
    if args.execute and preflight["status"] != "pass":
        parser.error("execution preflight failed: " + "; ".join(preflight["errors"]))
    commands = launcher.build_commands(
        root,
        workspace,
        result_root=result_root,
        dry_run=False,
        machine_id=machine_id,
        machine_label=payload["machine_label"],
        cpu_model=payload["cpu_model"],
        cpu_base_ghz=payload.get("cpu_base_ghz"),
        host_profile_id=str(payload["profile_id"]),
        host_profile_sha256=str(profile["sha256"]),
        # The controller re-checks the required power state before each task.
        host_settings={
            **payload["benchmark_settings"],
            "required_runtime_state": payload["required_runtime_state"],
        },
        quick=args.quick,
    )
    commands = commands_for_run(commands, workspace)
    plan = {
        "workspace_manifest_sha256": sha256_file(root / "workspace_manifest.json"),
        "run_kind": f"{run_kind}_quick" if args.quick else run_kind,
        "adapters": adapters,
        "mode": "execute" if args.execute else "print_only",
        "radiomic_calculation_started": bool(args.execute),
        "machine": {
            "machine_id": machine_id,
            "machine_label": payload["machine_label"],
            "host_profile_id": payload["profile_id"],
            "host_profile_sha256": profile["sha256"],
        },
        "execution_preflight": preflight,
        "commands": commands,
    }
    print(json.dumps(plan, indent=2))
    if not args.execute:
        return 0
    for command in commands:
        returncode = launcher._run_controller(command)
        if returncode != 0:
            return returncode if returncode > 0 else 128 - returncode
    return 0


def main(argv: list[str] | None = None) -> int:
    return launch(
        argv,
        description=__doc__,
        run_kind="pictologics_only",
        adapters=[PICTOLOGICS],
        workspace_for_disk_check=pictologics_workspace,
        commands_for_run=pictologics_commands,
    )


if __name__ == "__main__":
    raise SystemExit(main())
