"""Run the release controller with the timer worker around each adapter.

Usage (the split launcher calls it): ``python -m bench.morphology_split.controller
run <the options of bench.cli run>``

The controller of the release starts ``python -m bench.adapters.<name>_adapter``
for each task.  Here it starts the timer worker, which then runs that adapter.
The ledger, the time limit, the memory stop, the power check and the result
checks stay those of the release controller.

The release controller binds each run to the checksums of its timing code.
This module adds the split code to that list, so a changed timer stops a run
and a resume, as a changed adapter does.
"""

from __future__ import annotations

from typing import Sequence

from bench import cli, run
from bench.morphology_split import WORKER

# The split code inside the timed path, beside the timing code of the release.
SOURCES = tuple(
    f"bench/morphology_split/{name}.py" for name in ("__init__", "controller", "worker")
)


def worker_command(command: Sequence[str]) -> list[str]:
    """The adapter command with the timer worker in front of the adapter.

    The adapter module stays an argument of its own, so the controller still
    finds an adapter that a killed controller left behind.
    """

    command = list(command)
    module = command.index("-m") + 1
    if not command[module].startswith("bench.adapters."):
        raise ValueError(f"not an adapter command: {command[module]}")
    command.insert(module, WORKER)
    return command


def main(argv: list[str] | None = None) -> int:
    run._EXECUTION_SOURCE_FILES = (*run._EXECUTION_SOURCE_FILES, *SOURCES)
    start_adapter = run._run_process_command

    def start_worker(command, **options):
        return start_adapter(worker_command(command), **options)

    run._run_process_command = start_worker
    return cli.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
