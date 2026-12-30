"""Run one benchmark adapter with a timer around its OMBB and its MVEE code.

Usage (the split controller calls it):
``python -m bench.morphology_split.worker bench.adapters.<name>_adapter <adapter options>``

The adapter of the release runs unchanged.  This worker replaces the OMBB code
and the MVEE code of the library with the same code inside a timer, and adds
the times of each calculation call to the adapter result, under
``morphology_split``.  The core morphology time of a call is its total time
minus these two times.

The timed code of each library:

- Pictologics: the functions that calculate the OMBB and the MVEE features
  from the convex hull points.
- MEDimage: the functions that search the OMBB and the MVEE.
- MIRP: the ``compute`` call of the two OMBB and the two MVEE feature objects.
  MIRP clears its convex hull before the MVEE features, so the MVEE time holds
  a second hull calculation.  MIRP makes this calculation only for MVEE.

This file runs in the library environments (Python 3.10 and later) and
imports only the standard library and the adapter.
"""

from __future__ import annotations

import importlib
import sys
import time

PARTS = ("ombb", "mvee")
UNITS = ("ns", "entries")
# Library -> part -> (module, class or None, function).
TARGETS = {
    "pictologics": {
        "ombb": ("pictologics.features.morphology", None, "_get_ombb_features"),
        "mvee": ("pictologics.features.morphology", None, "_get_mvee_features"),
    },
    "medimage": {
        "ombb": ("MEDimage.biomarkers.morph", None, "min_oriented_bound_box"),
        "mvee": ("MEDimage.biomarkers.morph", None, "min_vol_ellipse"),
    },
    "mirp": {
        "ombb": (
            "mirp._features.morph_3d_features",
            "Feature3DOrientedMinimumBoundingBox",
            "compute",
        ),
        "mvee": (
            "mirp._features.morph_3d_features",
            "Feature3DMinimumEnvelopingEllipsoid",
            "compute",
        ),
    },
}


class Timers:
    """The OMBB and MVEE times of each calculation call of one process."""

    def __init__(self) -> None:
        self.calls: list[dict[str, int]] = []
        self.current: dict[str, int] | None = None
        self.warmup = False

    def part(self, name: str, function):
        """Return ``function`` with a timer that adds to the part ``name``."""

        def timed(*arguments, **options):
            start = time.perf_counter_ns()
            try:
                return function(*arguments, **options)
            finally:
                if self.current is not None:
                    self.current[f"{name}_ns"] += time.perf_counter_ns() - start
                    self.current[f"{name}_entries"] += 1

        return timed

    def call(self, compute):
        """Return ``compute`` as one calculation call with its own times."""

        def marked(*arguments):
            self.current = {f"{part}_{unit}": 0 for part in PARTS for unit in UNITS}
            try:
                return compute(*arguments)
            finally:
                self.calls.append(self.current)
                self.current = None

        return marked

    def summary(self, adapter: str) -> dict:
        calls = self.calls[1:] if self.warmup else self.calls
        result: dict = {
            "schema_version": 1,
            "timed_code": {
                part: ".".join(name for name in TARGETS[adapter][part] if name)
                for part in PARTS
            },
            "warmup": _seconds(self.calls[0]) if self.warmup and self.calls else None,
        }
        for part in PARTS:
            result[f"{part}_samples_sec"] = [
                call[f"{part}_ns"] / 1_000_000_000.0 for call in calls
            ]
            result[f"{part}_entries"] = [call[f"{part}_entries"] for call in calls]
        return result


def _seconds(call: dict[str, int]) -> dict:
    return {
        **{f"{part}_sec": call[f"{part}_ns"] / 1_000_000_000.0 for part in PARTS},
        **{f"{part}_entries": call[f"{part}_entries"] for part in PARTS},
    }


def install(adapter: str, timers: Timers) -> None:
    """Put the timers around the OMBB and MVEE code of the library."""

    for part, (module_name, class_name, function_name) in TARGETS[adapter].items():
        owner = importlib.import_module(module_name)
        if class_name:
            owner = getattr(owner, class_name)
        setattr(owner, function_name, timers.part(part, getattr(owner, function_name)))


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    module_name = arguments.pop(0)
    adapter = module_name.rsplit(".", 1)[-1].removesuffix("_adapter")
    if adapter not in TARGETS:
        raise SystemExit(f"no OMBB and MVEE timers for {module_name}")

    from bench.adapters import base

    timers = Timers()
    module = importlib.import_module(module_name)
    if adapter == "medimage":
        # The adapter loads MEDimage through its own module loader.
        module._medimage_modules()
    install(adapter, timers)

    run_timed = base.run_timed_computation

    def run_with_timers(compute_fn, *, no_warmup=False, **options):
        timers.warmup = not no_warmup
        return run_timed(timers.call(compute_fn), no_warmup=no_warmup, **options)

    base.run_timed_computation = run_with_timers
    write = module.write_json

    def write_with_split(payload: dict) -> None:
        payload["morphology_split"] = timers.summary(adapter)
        write(payload)

    module.write_json = write_with_split
    return module.main(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
