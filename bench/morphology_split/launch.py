"""Launch the morphology split run: the morphology group, with OMBB and MVEE timers.

This launcher reuses the checks and the controller commands of the release
launcher, as the Pictologics-only launcher does.  It changes only what this run
must change: the controller module, the libraries, the group, the run ID and
the progress counters.  The contract, the cases, the repeats, the time limit,
the memory budget and the skip rules stay those of the full run.

Usage (the runner calls it): ``python -m bench.morphology_split.launch
--result-root DIR --host-profile FILE [--quick] [--execute --confirm CALCULATE]``
"""

from __future__ import annotations

from typing import Any

from bench.morphology_split import ADAPTERS, GROUP, RUN_KIND
from bench.reproduce.pictologics_only import _set, _value, launch
from scripts import launch_benchmark as launcher

CONTROLLER = "bench.morphology_split.controller"
# The only options in which a split command differs from the command of the
# full run, beside the controller module.
CHANGED_OPTIONS = (
    "--adapters",
    "--families",
    "--run-id",
    "--project-total-tasks",
    "--project-task-offset",
)


def split_workspace(workspace: dict[str, Any]) -> dict[str, Any]:
    """The workspace as the launcher's disk check sees a split run.

    This run computes one task for each case, split library and repeat.
    """

    inventory = workspace["task_inventory"]
    eligible = (
        int(inventory["totals"]["case_count"])
        * len(ADAPTERS)
        * int(inventory["fresh_process_repeats"])
    )
    totals = {**inventory["totals"], "eligible_calculation_tasks": eligible}
    return {**workspace, "task_inventory": {**inventory, "totals": totals}}


def split_commands(
    commands: list[list[str]], workspace: dict[str, Any]
) -> list[list[str]]:
    """Turn the release launcher's commands into split commands."""

    scheduled = list(workspace["adapter_order"])
    adapters = [name for name in scheduled if name in ADAPTERS]
    if len(adapters) != len(ADAPTERS):
        raise ValueError(f"the workspace does not schedule {', '.join(ADAPTERS)}")
    if len(commands) != len(launcher.PILLARS):
        raise ValueError("expected one controller command for each pillar")
    # The full run has one task for each library and group; this run has one
    # task for each split library.
    full = len(scheduled) * int(workspace["task_inventory"]["family_count"])
    result = []
    for (pillar, _), original in zip(launcher.PILLARS, commands):
        if _value(original, "--adapters").split(",") != scheduled:
            raise ValueError(f"unexpected library list in the {pillar} command")
        command = list(original)
        command[command.index("bench.cli")] = CONTROLLER
        _set(command, "--adapters", ",".join(adapters))
        _set(command, "--families", GROUP)
        _set(command, "--run-id", f"{_value(original, '--run-id')}_{RUN_KIND}")
        for option in ("--project-total-tasks", "--project-task-offset"):
            tasks = int(_value(original, option)) * len(adapters)
            if tasks % full:
                raise ValueError(f"{option} does not fit {full} tasks for each case")
            _set(command, option, str(tasks // full))
        result.append(command)
    return result


def main(argv: list[str] | None = None) -> int:
    return launch(
        argv,
        description=__doc__,
        run_kind=RUN_KIND,
        adapters=list(ADAPTERS),
        workspace_for_disk_check=split_workspace,
        commands_for_run=split_commands,
    )


if __name__ == "__main__":
    raise SystemExit(main())
