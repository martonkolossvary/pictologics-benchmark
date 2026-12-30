from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from bench.figures import performance


def _record(
    adapter: str,
    size: int,
    repeat: int,
    *,
    status: str = "measured",
    duration: float = 1.0,
) -> dict:
    return {
        "task_status": status,
        "adapter": adapter,
        "workload": "family:group_texture",
        "dataset": "pictologics_pillar2_a1",
        "case_id": f"p2_a1_n{size:03d}",
        "subject_id": "reference",
        "mask_id": "A1",
        "modality": "synthetic",
        "size": size,
        "repeat": repeat,
        "mask_voxels": size**3 // 2,
        "image_voxels": size**3,
        "duration_sec": duration if status == "measured" else None,
        "cpu_time_sec": duration if status == "measured" else None,
        "incremental_calculation_peak_rss_bytes": 2e6 if status == "measured" else None,
        "host_peak_memory_in_use_bytes": 3e8 + size**3
        if status == "measured"
        else None,
        "peak_rss_bytes": 2.5e8 + size**3 if status == "measured" else None,
        "worker_ready_rss_bytes": 2e8,
        "load_sec": 1.0,
        "setup_sec": 0.01,
        "censor_lower_bound_sec": 130.0 if status == "timed_out_censored" else None,
        "memory_budget_bytes": 4e10,
        "per_call_timeout_sec": 120.0,
    }


def _pillar1_records(
    adapter: str, group: str, repeat: int, sizes: tuple[int, ...]
) -> list[dict]:
    """Masks M1 and M2 of one noise level; M2 takes longer."""

    records = []
    for size in sizes:
        for mask, factor in (("M1", 1.0), ("M2", 1.5)):
            record = _record(adapter, size, repeat, duration=factor * 0.01 * size)
            record.update(
                workload=f"family:{group}",
                dataset="pictologics_pillar1",
                subject_id="low_noise",
                mask_id=mask,
                case_id=f"p1_low_noise_{mask.lower()}_n{size:03d}",
            )
            records.append(record)
    return records


def _ledger(directory: Path, records: list[dict]) -> Path:
    directory.mkdir(parents=True)
    connection = sqlite3.connect(directory / "benchmark.sqlite3")
    connection.execute(
        "CREATE TABLE tasks (ordinal INTEGER, started_at REAL, record_json TEXT)"
    )
    connection.executemany(
        "INSERT INTO tasks VALUES (?, ?, ?)",
        [
            (index, float(index), json.dumps(record))
            for index, record in enumerate(records)
        ],
    )
    connection.commit()
    connection.close()
    return directory


class PerformanceFigureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        records = []
        for size in (32, 64, 128):
            for repeat in (1, 2, 3):
                records.append(
                    _record("pictologics", size, repeat, duration=0.01 * size)
                )
                slow = "timed_out_censored" if size == 128 else "measured"
                records.append(
                    _record("mirp", size, repeat, status=slow, duration=0.05 * size)
                )
        self.run_dir = _ledger(self.root / "run", records)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_a_timeout_never_gets_a_value(self) -> None:
        summary = performance.cells(performance.load_records([self.run_dir]))
        censored = summary.loc[
            (summary["adapter"] == "mirp") & (summary["size"] == 128)
        ].iloc[0]
        self.assertTrue(np.isnan(censored["median"]))
        self.assertEqual(censored["bound"], 130.0)
        self.assertEqual(censored["code"], "T")

    def test_censored_pairs_make_the_ratio_a_lower_bound(self) -> None:
        summary = performance.cells(performance.load_records([self.run_dir]))
        table = performance.paired_ratios(summary, synthetic_size=128)
        row = table.loc[table["adapter"] == "mirp"].iloc[0]
        self.assertTrue(row["lower_bound"])
        self.assertAlmostEqual(row["ratio"], 130.0 / (0.01 * 128))

    def test_a_pictologics_timeout_makes_the_ratio_an_upper_bound(self) -> None:
        records = []
        for repeat in (1, 2, 3):
            records.append(
                _record("pictologics", 128, repeat, status="timed_out_censored")
            )
            records.append(_record("mirp", 128, repeat, duration=50.0))
        frame = performance.prepare_records(performance.pd.DataFrame(records))
        table = performance.paired_ratios(performance.cells(frame))
        row = table.loc[table["adapter"] == "mirp"].iloc[0]
        self.assertTrue(row["upper_bound"])
        self.assertFalse(row["lower_bound"])
        self.assertEqual(row["not_estimable"], 0)
        self.assertAlmostEqual(row["ratio"], 50.0 / 130.0)

    def test_pillar1_noise_levels_are_never_pooled(self) -> None:
        records = []
        for noise, factor in (("low_noise", 1.0), ("high_noise", 2.0)):
            for mask in ("M1", "M2", "M3", "M4"):
                for adapter, scale in (("pictologics", 1.0), ("mirp", factor)):
                    for repeat in (1, 2, 3):
                        record = _record(adapter, 128, repeat, duration=scale)
                        record.update(
                            dataset="pictologics_pillar1",
                            subject_id=noise,
                            mask_id=mask,
                            case_id=f"p1_{noise}_{mask}_n128",
                        )
                        records.append(record)
        frame = performance.prepare_records(performance.pd.DataFrame(records))
        table = performance.paired_ratios(performance.cells(frame)).set_index("dataset")
        self.assertEqual(
            set(table.index),
            {"Pillar 1, 128³, low noise", "Pillar 1, 128³, high noise"},
        )
        self.assertAlmostEqual(table.loc["Pillar 1, 128³, high noise", "ratio"], 2.0)
        # The masks share one scene, so the interval is their range.
        self.assertEqual(table.loc["Pillar 1, 128³, low noise", "interval"], "range")

    def test_slopes_use_common_sizes_and_count_timeouts(self) -> None:
        records = []
        for size in (64, 96, 128, 192, 256):
            for repeat in (1, 2, 3):
                records.append(
                    _record("pictologics", size, repeat, duration=1e-6 * size**3)
                )
                slow = "timed_out_censored" if size == 256 else "measured"
                record = _record(
                    "mirp", size, repeat, status=slow, duration=1e-5 * size**3
                )
                if slow != "measured":
                    record["censor_lower_bound_sec"] = 200.0
                records.append(record)
        frame = performance.prepare_records(performance.pd.DataFrame(records))
        table = performance.slope_table(performance.cells(frame)).set_index("package")
        self.assertEqual(table.loc["Pictologics", "sizes"], "64, 96, 128, 192")
        self.assertEqual(table.loc["Pictologics", "n"], 4)
        self.assertAlmostEqual(table.loc["MIRP", "slope"], 1.0, places=2)
        self.assertEqual(table.loc["MIRP", "n_timeouts"], 1)
        self.assertTrue(np.isfinite(table.loc["MIRP", "slope_censored"]))

    def test_every_figure_fits_all_timed_groups(self) -> None:
        from bench.figures import style

        records = []
        for group, _ in style.GROUPS:
            for size in (32, 64, 128):
                for repeat in (1, 2, 3):
                    for adapter, factor in (("pictologics", 0.01), ("mirp", 0.05)):
                        record = _record(adapter, size, repeat, duration=factor * size)
                        record["workload"] = f"family:{group}"
                        records.append(record)
        run_dir = _ledger(self.root / "all_groups", records)
        figures = performance.build_performance_figures(
            [run_dir], self.root / "all_groups_figures"
        )
        self.assertIn("figure4_runtime_scaling", {f["figure_id"] for f in figures})

    def test_short_calls_do_not_stretch_the_parallel_work_axis(self) -> None:
        from bench.figures import style

        # On Windows a call below 10 ms can show a CPU/wall ratio of 50 on two
        # cores; only the longer calls set the axis.
        summary = performance.pd.DataFrame(
            {"group": group, "adapter": adapter, "R": r, "median": median}
            | {"cpu_ratio": 50.0 if median < 0.01 else 1.5}
            for group, _ in style.GROUPS
            for adapter in ("pictologics", "mirp")
            for r, median in ((1e3, 0.0004), (1e5, 0.2), (1e6, 2.0))
        )
        with mock.patch.object(style, "save", wraps=style.save) as save:
            record = performance.parallel_work(
                summary, self.root / "parallel", logical_cpus=2
            )
        self.assertEqual(record["figure_id"], "figureS5_parallel_work")
        fig = save.call_args.args[0]
        panels = fig.axes[: len(style.GROUPS)]
        self.assertLess(max(ax.get_ylim()[1] for ax in panels), 5.0)
        # Many calls sit on the lines at one core and at the core count, so
        # the key names the lines and no panel has a line label.
        self.assertEqual([text.get_text() for ax in panels for text in ax.texts], [])
        (key_text,) = fig.axes[len(style.GROUPS)].texts
        self.assertIn("one core (at 1)", key_text.get_text())
        self.assertIn("all 2 logical cores (at 2)", key_text.get_text())
        self.assertIn("the line at 2 marks all 2 logical cores", record["caption"])

    def test_the_key_explains_the_timeout_marks_that_each_figure_draws(self) -> None:
        from bench.figures import style

        summary = performance.cells(performance.load_records([self.run_dir]))
        keys, alt = {}, {}
        for name, draw in (
            ("runtime", performance.runtime_scaling),
            ("memory", performance.memory_scaling),
        ):
            with mock.patch.object(style, "save", wraps=style.save) as save:
                alt[name] = draw(summary, self.root / name)["alt_text"]
            fig = save.call_args.args[0]
            keys[name] = " ".join(
                text.get_text() for ax in fig.axes for text in ax.texts
            )
        # Runtime: a timeout is an open marker with an arrow at its bound.
        self.assertIn("open marker with arrow: timeout", keys["runtime"])
        self.assertNotIn("T  timed out", keys["runtime"])
        # Memory: a timeout has no value, so the strip and the key give T.
        self.assertIn("T  timed out", keys["memory"])
        self.assertNotIn("open marker with arrow", keys["memory"])
        self.assertTrue(alt["runtime"].startswith("One log-log line chart, one for"))
        self.assertIn("for two packages", alt["runtime"])
        self.assertIn("Calls of MIRP time out at some grid sizes.", alt["runtime"])

    def test_a_timeout_followed_by_skips_still_gets_its_key_line(self) -> None:
        from bench.figures import style

        # After the first repeat times out, the branch skips the other two:
        # the cell's letter is S, but the figure draws the timeout.
        records = [
            _record(adapter, size, repeat, duration=0.01 * size)
            for adapter in ("pictologics", "mirp")
            for size in (32, 64)
            for repeat in (1, 2, 3)
        ]
        records += [_record("pictologics", 128, repeat) for repeat in (1, 2, 3)]
        records += [
            _record("mirp", 128, 1, status="timed_out_censored"),
            _record("mirp", 128, 2, status="skipped_policy"),
            _record("mirp", 128, 3, status="skipped_policy"),
        ]
        summary = performance.cells(
            performance.prepare_records(performance.pd.DataFrame(records))
        )
        with mock.patch.object(style, "save", wraps=style.save) as save:
            record = performance.runtime_scaling(summary, self.root / "skips")
        fig = save.call_args.args[0]
        key = " ".join(text.get_text() for ax in fig.axes for text in ax.texts)
        self.assertIn("open marker with arrow: timeout", key)
        self.assertIn("S  skipped, earlier stop", key)
        self.assertIn("Calls of MIRP time out at some grid sizes.", record["alt_text"])

    def test_the_key_explains_u_only_where_a_strip_draws_the_letter(self) -> None:
        from bench.figures import style

        def key_of(name: str, records: list[dict]) -> str:
            summary = performance.cells(
                performance.prepare_records(performance.pd.DataFrame(records))
            )
            with mock.patch.object(style, "save", wraps=style.save) as save:
                performance.runtime_scaling(summary, self.root / name)
            fig = save.call_args.args[0]
            return " ".join(text.get_text() for ax in fig.axes for text in ax.texts)

        measured = [
            _record(adapter, size, repeat, duration=0.01 * size)
            for adapter in ("pictologics", "pyradiomics")
            for size in (32, 64, 128)
            for repeat in (1, 2, 3)
        ]

        def unsupported(record: dict) -> dict:
            return _record(
                record["adapter"],
                record["size"],
                record["repeat"],
                status="unsupported",
            )

        # No size of the group is implemented: the strip says so in words,
        # and the key needs no letter for it.
        none = [
            unsupported(record) if record["adapter"] == "pyradiomics" else record
            for record in measured
        ]
        key = key_of("none", none)
        self.assertIn("not implemented", key)
        self.assertNotIn("U  not implemented", key)
        # One size is not implemented: the strip draws U, and the key explains it.
        some = [
            unsupported(record)
            if record["adapter"] == "pyradiomics" and record["size"] == 128
            else record
            for record in measured
        ]
        self.assertIn("U  not implemented", key_of("some", some))

    def test_every_figure_passes_the_layout_checks(self) -> None:
        records = performance.build_performance_figures(
            [self.run_dir], self.root / "figures"
        )
        names = {record["figure_id"] for record in records}
        self.assertIn("figure4_runtime_scaling", names)
        self.assertIn("figure5_runtime_ratio", names)
        self.assertIn("figureS7_outcome_map", names)
        alt = {record["figure_id"]: record["alt_text"] for record in records}
        # The MIRP timeout makes a lower bound above 1.
        self.assertIn("1 of the 1 markers lie above 1", alt["figure5_runtime_ratio"])
        # Two packages at three sizes; the MIRP tile at 128 timed out.
        self.assertIn("5 of the 6 tiles are solid black", alt["figureS7_outcome_map"])
        for table in (
            "tableS5_loglog_slopes.csv",
            "data_task_records.csv",
            "data_cells.csv",
            "data_ratio_cases.csv",
            "data_ratio_summary.csv",
        ):
            self.assertTrue((self.root / "figures" / "tables" / table).is_file())

    def test_a_pictologics_only_run_draws_every_figure_but_the_ratios(self) -> None:
        from bench.figures import style

        # The three pillars of a Pictologics-only run: one library, no pairs.
        records = []
        for group, _ in style.GROUPS:
            for repeat in (1, 2, 3):
                for size in (32, 64, 128):
                    record = _record("pictologics", size, repeat, duration=0.01 * size)
                    records.append(record | {"workload": f"family:{group}"})
                records += _pillar1_records("pictologics", group, repeat, (32, 64, 128))
                for modality in ("ct", "mri"):
                    record = _record("pictologics", 64, repeat, duration=0.2)
                    record.update(
                        workload=f"family:{group}",
                        dataset="ibsi2_phase3",
                        subject_id="STS_001",
                        mask_id="GTV",
                        modality=modality,
                        case_id=f"STS_001_{modality}",
                    )
                    records.append(record)
        run_dir = _ledger(self.root / "solo", records)
        output = self.root / "solo_figures"
        names = {
            record["figure_id"]
            for record in performance.build_performance_figures([run_dir], output)
        }
        self.assertIn("figure4_runtime_scaling", names)
        self.assertIn("figureS3_mask_effect", names)
        self.assertIn("figureS4_patient_runtime", names)
        self.assertNotIn("figure5_runtime_ratio", names)
        self.assertNotIn("figureS6_ratio_by_size", names)
        self.assertTrue((output / "tables" / "data_cells.csv").is_file())
        self.assertFalse((output / "tables" / "data_ratio_cases.csv").exists())

    def test_the_mask_figure_fits_the_ten_pillar1_sizes(self) -> None:
        from bench.figures import style

        # The sizes and groups of the release: the labels must not crowd.
        sizes = (32, 48, 64, 96, 128, 192, 256, 320, 384, 512)
        records = [
            record
            for group, _ in style.GROUPS
            for repeat in (1, 2, 3)
            for adapter in ("pictologics", "mirp")
            for record in _pillar1_records(adapter, group, repeat, sizes)
        ]
        frame = performance.prepare_records(performance.pd.DataFrame(records))
        record = performance.mask_effect(performance.cells(frame), self.root / "masks")
        self.assertEqual(record["figure_id"], "figureS3_mask_effect")

    def _outcome_map_texts(self, records: list[dict]) -> tuple[dict, set, list, list]:
        """Draw Figure S7; return its record, tile labels, panel titles and,
        for each panel, the lengths of the measured-share bars."""

        from matplotlib.colors import to_hex

        from bench.figures import style

        frame = performance.prepare_records(performance.pd.DataFrame(records))
        with mock.patch.object(style, "save", wraps=style.save) as save:
            record = performance.outcome_map(frame, self.root / "outcomes")
        fig = save.call_args.args[0]
        labels = {text.get_text() for ax in fig.axes for text in ax.texts}
        bars = [
            sorted(
                round(patch.get_width(), 3)
                for patch in ax.patches
                if patch.get_height() == 0.1
                and to_hex(patch.get_facecolor()) == "#252525"
            )
            for ax in fig.axes
        ]
        return record, labels, [ax.get_title(loc="left") for ax in fig.axes], bars

    def test_partly_measured_tiles_show_their_share_as_a_bar(self) -> None:
        from bench.figures import style

        # The release: ten sizes, 36 tasks per Pillar 1 tile (four masks, three
        # noise levels, three repeats) and 3 per Pillar 2 tile. A tile is then
        # about 6 mm wide, too narrow for text such as "M 35": the letter and a
        # bar for the measured share must pass the layout checks.
        sizes = (32, 48, 64, 96, 128, 192, 256, 320, 384, 512)
        stop = "memory_exceeded_censored"
        records = []
        for adapter in ("pictologics", "pyradiomics"):
            for group, _ in style.GROUPS:
                for size in sizes:
                    partly = adapter == "pyradiomics" and group == "group_texture"
                    partly = partly and size >= 320
                    for index in range(36):
                        noise = ("low_noise", "reference_noise", "high_noise")[
                            index // 12
                        ]
                        mask = f"M{index // 3 % 4 + 1}"
                        record = _record(
                            adapter,
                            size,
                            index % 3 + 1,
                            status=stop if partly and index == 0 else "measured",
                        )
                        record.update(
                            workload=f"family:{group}",
                            dataset="pictologics_pillar1",
                            subject_id=noise,
                            mask_id=mask,
                            case_id=f"p1_{noise}_{mask.lower()}_n{size:03d}",
                        )
                        records.append(record)
                    for repeat in (1, 2, 3):
                        status = stop if partly and repeat == 1 else "measured"
                        record = _record(adapter, size, repeat, status=status)
                        records.append(record | {"workload": f"family:{group}"})
        record, labels, titles, bars = self._outcome_map_texts(records)
        self.assertEqual(record["figure_id"], "figureS7_outcome_map")
        self.assertEqual(labels, {"M"})
        self.assertEqual(bars, [[0.875] * 3, [0.6] * 3])
        self.assertEqual(
            titles,
            ["Pillar 1 (pooled, 36 tasks per tile)", "Pillar 2 (3 tasks per tile)"],
        )
        self.assertIn(
            "A black bar along the bottom of a lettered tile gives the share",
            record["caption"],
        )
        self.assertIn("and six tiles also show a bar", record["alt_text"])

    def test_one_partly_measured_tile_is_named_in_the_alt_text(self) -> None:
        records = [
            _record("mirp", size, repeat) for size in (32, 64) for repeat in (1, 2, 3)
        ]
        records += [
            _record("mirp", 128, 1),
            _record("mirp", 128, 2, status="timed_out_censored"),
        ]
        record, labels, titles, bars = self._outcome_map_texts(records)
        self.assertEqual(labels, {"T"})
        self.assertEqual(bars, [[0.45]])
        self.assertIn("and one tile also shows a bar", record["alt_text"])

    def test_tiles_of_unequal_size_show_their_share_without_a_title_count(
        self,
    ) -> None:
        # Pillar 1 holds six tasks in every tile; Pillar 2 holds two or three,
        # so its title gives no tasks per tile.
        records = [
            record
            for repeat in (1, 2, 3)
            for record in _pillar1_records("mirp", "group_texture", repeat, (32, 64))
        ]
        records[-1].update(
            task_status="timed_out_censored",
            duration_sec=None,
            cpu_time_sec=None,
            censor_lower_bound_sec=130.0,
        )
        records += [
            _record("mirp", size, repeat) for size in (32, 64) for repeat in (1, 2, 3)
        ]
        records += [
            _record("mirp", 128, 1),
            _record("mirp", 128, 2, status="timed_out_censored"),
        ]
        record, labels, titles, bars = self._outcome_map_texts(records)
        self.assertEqual(labels, {"T"})
        self.assertEqual(bars, [[0.75], [0.45]])
        self.assertEqual(titles, ["Pillar 1 (pooled, 6 tasks per tile)", "Pillar 2"])
        self.assertIn("data_cells.csv gives the counts", record["caption"])


class CommunityFigureTests(unittest.TestCase):
    def test_machines_sit_side_by_side_from_their_packages(self) -> None:
        import gzip

        from bench.figures import community

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for machine, speed in (("macos-a-1111", 1.0), ("linux-b-2222", 2.0)):
                folder = root / "submissions" / machine / "2026-11-01"
                records = [
                    _record(adapter, size, repeat, duration=factor * speed * size)
                    for size in (32, 64)
                    for repeat in (1, 2, 3)
                    for adapter, factor in (("pictologics", 0.01), ("mirp", 0.05))
                ]
                for pillar in community.PILLARS:
                    (folder / pillar).mkdir(parents=True)
                    lines = [json.dumps({"record": record}) for record in records]
                    (folder / pillar / "tasks.jsonl.gz").write_bytes(
                        gzip.compress(("\n".join(lines) + "\n").encode())
                    )
                (folder / "submission.json").write_text(
                    json.dumps({"platform_key": "Linux-x86_64"}), encoding="utf-8"
                )
            table = community.machine_ratios(root / "submissions")
            self.assertEqual(set(table["machine"]), {"macos-a-1111", "linux-b-2222"})
            # The same relative speed on both machines, whatever the absolute time.
            ratios = table.loc[table["dataset"].str.startswith("Pillar 2"), "ratio"]
            np.testing.assert_allclose(ratios.to_numpy(), 5.0)
            record = community.community_figure(
                root / "submissions", root / "figures", dataset="Pillar 2, 64³"
            )
            self.assertTrue((root / "figures" / f"{record['figure_id']}.pdf").is_file())

    def test_pictologics_only_packages_join_the_hardware_figure_only(self) -> None:
        import gzip

        from bench.figures import community

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            packages = (
                ("macos-a-1111", "2026-11-01", "all", ("pictologics", "mirp"), 1.0),
                (
                    "linux-b-2222",
                    "2026-11-02-pictologics",
                    "pictologics",
                    ("pictologics",),
                    2.0,
                ),
                # A later morphology split package of the first machine times
                # one group only; it never stands in for the full run.
                (
                    "macos-a-1111",
                    "2026-11-03-morphology-split",
                    "morphology-split",
                    ("pictologics", "mirp"),
                    5.0,
                ),
            )
            for machine, name, scope, adapters, speed in packages:
                folder = root / "submissions" / machine / name
                records = [
                    _record(adapter, size, repeat, duration=0.01 * speed * size)
                    for size in (32, 64)
                    for repeat in (1, 2, 3)
                    for adapter in adapters
                ]
                for pillar in community.PILLARS:
                    (folder / pillar).mkdir(parents=True)
                    lines = [json.dumps({"record": record}) for record in records]
                    (folder / pillar / "tasks.jsonl.gz").write_bytes(
                        gzip.compress(("\n".join(lines) + "\n").encode())
                    )
                (folder / "submission.json").write_text(
                    json.dumps({"platform_key": "Linux-x86_64", "scope": scope}),
                    encoding="utf-8",
                )
                (folder / "host_profile.json").write_text(
                    json.dumps({"machine_label": f"CPU {machine} (8-thread CPU)"}),
                    encoding="utf-8",
                )
            ratios = community.machine_ratios(root / "submissions")
            self.assertEqual(set(ratios["machine"]), {"macos-a-1111"})
            times = community.pictologics_times(root / "submissions")
            self.assertEqual(set(times["machine"]), {"macos-a-1111", "linux-b-2222"})
            self.assertEqual(
                set(times["run_kind"]), {"full run", "Pictologics-only run"}
            )
            medians = times.set_index(["machine", "size"])["median"]
            self.assertAlmostEqual(
                medians[("linux-b-2222", 64)], 2 * medians[("macos-a-1111", 64)]
            )
            record = community.pictologics_hardware_figure(
                root / "submissions", root / "figures"
            )
            self.assertTrue((root / "figures" / f"{record['figure_id']}.pdf").is_file())
            self.assertTrue(
                (root / "figures" / "table_community_pictologics_times.csv").is_file()
            )


if __name__ == "__main__":
    unittest.main()
