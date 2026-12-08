from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from matplotlib import font_manager
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle

from bench.figures import style
from bench.figures.checks import (
    accessibility_views,
    check_figure,
    place_reference_labels,
)

MARKER_SIZE = 14.0  # points squared, as in the scatter plots of the figures


def _labelled_line(markers: list[tuple[float, float]], **line) -> tuple:
    """Draw markers and one labelled reference line, then place the label.

    Return the label and the number of markers that touch its box.
    """

    with style.figure(89, 40) as fig:
        ax = fig.subplots()
        x, y = np.asarray(markers, dtype=float).T
        ax.scatter(x, y, s=MARKER_SIZE, color=style.ADAPTER["pictologics"].color)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        style.reference_line(ax, **line)
        place_reference_labels(fig)
        (label,) = ax.texts
        box = label.get_window_extent(fig.canvas.get_renderer())
        centres = ax.transData.transform(np.column_stack([x, y]))
        radius = np.sqrt(MARKER_SIZE) / 2 * fig.dpi / 72
    nearest = np.column_stack(
        [np.clip(centres[:, 0], box.x0, box.x1), np.clip(centres[:, 1], box.y0, box.y1)]
    )
    touching = int((np.hypot(*(centres - nearest).T) < radius).sum())
    return label, touching


class RequireFontTests(unittest.TestCase):
    """matplotlib's cached font list misses a font installed after it."""

    def setUp(self) -> None:
        self.manager = font_manager.fontManager
        self.listed = list(self.manager.ttflist)
        if not any(entry.name == style.FONT for entry in self.listed):
            self.skipTest(f"{style.FONT} is not installed")
        # The search keeps its answers: start and end without them.
        font_manager.FontManager._findfont_cached.cache_clear()
        self.addCleanup(font_manager.FontManager._findfont_cached.cache_clear)
        without = [entry for entry in self.listed if entry.name != style.FONT]
        patcher = mock.patch.object(self.manager, "ttflist", without)
        patcher.start()
        self.addCleanup(patcher.stop)

    def new_list(self, entries: list):
        """Patch the rebuild of the font list to give these fonts."""

        rebuilt = SimpleNamespace(**{**vars(self.manager), "ttflist": entries})
        return mock.patch.object(
            font_manager, "_load_fontmanager", return_value=rebuilt
        )

    def test_a_font_installed_after_the_list_is_found(self) -> None:
        with self.new_list(self.listed) as load:
            found = style.require_font()
        load.assert_called_once_with(try_read_cache=False)
        self.assertTrue(Path(found).is_file())

    def test_a_missing_font_fails_after_one_new_list(self) -> None:
        with self.new_list(list(self.manager.ttflist)) as load:
            with self.assertRaisesRegex(RuntimeError, "require the Arial font"):
                style.require_font()
        load.assert_called_once_with(try_read_cache=False)


class FigureStyleTests(unittest.TestCase):
    def test_every_adapter_has_its_own_marker_line_and_hatch(self) -> None:
        for field in ("marker", "linestyle", "hatch", "color"):
            values = [str(getattr(adapter, field)) for adapter in style.ADAPTERS]
            self.assertEqual(len(values), len(set(values)), field)

    def test_adapter_colours_reach_three_to_one_on_white(self) -> None:
        for adapter in style.ADAPTERS:
            self.assertGreaterEqual(
                style.contrast_ratio(adapter.color, style.WHITE), 3.0, adapter.key
            )

    def test_outcome_text_and_neighbouring_fills_pass_contrast(self) -> None:
        for outcome in style.OUTCOMES:
            self.assertGreaterEqual(
                style.contrast_ratio(outcome.text_color, outcome.fill), 4.5, outcome.key
            )
        passed, failed = style.OUTCOME["passed"].fill, style.OUTCOME["failed"].fill
        self.assertGreaterEqual(style.contrast_ratio(passed, failed), 3.0)
        self.assertGreaterEqual(style.contrast_ratio(failed, style.WHITE), 3.0)

    def test_text_below_the_minimum_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least"):
            style.rc_params(7.0)

    def test_checks_find_small_and_overlapping_text(self) -> None:
        with style.figure(89, 40) as fig:
            ax = fig.subplots()
            ax.text(0.5, 0.5, "first label")
            ax.text(0.5, 0.5, "second label")
            ax.text(0.1, 0.1, "tiny", fontsize=6)
            problems = check_figure(fig)
        self.assertTrue(any("overlaps" in problem for problem in problems))
        self.assertTrue(any("below" in problem for problem in problems))

    def test_checks_find_a_mark_too_faint_to_see(self) -> None:
        # A pale tint without an outline: 1.5:1 on white.
        with style.figure(89, 40) as fig:
            ax = fig.subplots()
            ax.scatter([1, 2], [1, 2], s=MARKER_SIZE, color="#F9C8CE", linewidth=0)
            problems = check_figure(fig)
        self.assertEqual(len(problems), 1)
        self.assertIn("mark below 3:1", problems[0])

    def test_a_pale_or_see_through_mark_with_a_full_outline_passes(self) -> None:
        pyradiomics = style.ADAPTER["pyradiomics"].color
        with style.figure(89, 40) as fig:
            ax = fig.subplots()
            ax.scatter(
                [1], [1], s=MARKER_SIZE, facecolor="#F9C8CE", edgecolor=style.INK
            )
            # As in Figure S8: a see-through face, the outline in full colour.
            ax.scatter(
                [2],
                [2],
                s=MARKER_SIZE,
                facecolor=to_rgba(pyradiomics, 0.4),
                edgecolor=pyradiomics,
                linewidth=0.3,
            )
            ax.plot([1, 2], [2, 1], color=pyradiomics, marker="s", mec=style.INK)
            ax.axhline(1.5, color=style.REFERENCE_LINE)
            self.assertEqual(check_figure(fig), [])

    def test_a_see_through_line_is_too_faint(self) -> None:
        with style.figure(89, 40) as fig:
            ax = fig.subplots()
            ax.plot([1, 2], [2, 1], color=style.ADAPTER["pictologics"].color, alpha=0.3)
            problems = check_figure(fig)
        self.assertEqual(len(problems), 1)
        self.assertIn("Line2D", problems[0])

    def test_marks_on_an_image_are_judged_on_the_image_not_here(self) -> None:
        # A white outline shows on dark tissue; the plain background is hidden.
        with style.figure(89, 40) as fig:
            ax = fig.subplots()
            values = np.add.outer(np.arange(20.0), np.arange(20.0))
            ax.imshow(values, cmap="gray")
            ax.contour(values, levels=[20.0], colors=style.WHITE)
            ax.plot([2, 8], [2, 8], color=style.WHITE)
            self.assertEqual(check_figure(fig), [])

    def test_checks_find_text_that_runs_over_the_border_of_its_cell(self) -> None:
        with style.figure(89, 40) as fig:
            ax = fig.subplots()
            ax.set_xlim(0, 4)
            ax.set_ylim(0, 1)
            for left in (0, 2):
                ax.add_patch(
                    Rectangle(
                        (left + 0.1, 0.2),
                        0.8,
                        0.6,
                        facecolor=style.WHITE,
                        edgecolor=style.INK,
                        hatch="//",
                    )
                )
            box = {"facecolor": style.WHITE, "edgecolor": "none", "pad": 2.0}
            ax.text(0.5, 0.5, "fits", ha="center", va="center", bbox=box)
            ax.text(2.5, 0.5, "far too wide for this cell", ha="center", va="center")
            problems = check_figure(fig)
        self.assertEqual(
            problems,
            ["text runs over the border of its box: 'far too wide for this cell'"],
        )

    def test_counts_and_names_read_as_running_text(self) -> None:
        self.assertEqual(style.counted(1, "package"), "one package")
        self.assertEqual(style.counted(6, "feature group"), "six feature groups")
        self.assertEqual(style.counted(12, "data set"), "12 data sets")
        self.assertEqual(style.listed(["MIRP"]), "MIRP")
        self.assertEqual(style.listed(["A", "B", "C"]), "A, B and C")
        self.assertEqual(style.share(0, 83), "none of the 83")
        self.assertEqual(style.share(1754, 1754), "all 1,754")
        self.assertEqual(style.share(3, 174), "3 of the 174")
        self.assertEqual(style.share(1, 1), "1 of the 1")

    def test_a_clear_reference_label_keeps_its_usual_place(self) -> None:
        markers = [(x, 0.45) for x in np.linspace(0.0, 0.3, 20)]
        label, touching = _labelled_line(markers, y=0.5, label="limit per call")
        self.assertEqual(label.xy[0], 1.0)
        self.assertEqual(label.get_horizontalalignment(), "right")
        self.assertEqual(label.get_verticalalignment(), "top")
        self.assertEqual(touching, 0)
        self.assertEqual(label.get_path_effects(), [])

    def test_a_covered_reference_label_moves_along_its_line(self) -> None:
        # Markers on both sides of the right part of the line cover the usual
        # place and the place above the line; the label slides to the left.
        along = np.linspace(0.6, 1.0, 40)
        markers = [(x, y) for x in along for y in (0.45, 0.55)]
        label, touching = _labelled_line(markers, y=0.5, label="limit per call")
        # The label ends 2 pt left of its anchor, so it is clear at 0.6.
        self.assertLessEqual(round(label.xy[0], 6), 0.6)
        self.assertEqual(label.xy[1], 0.5)
        self.assertEqual(label.get_text(), "limit per call")
        self.assertEqual(touching, 0)
        self.assertEqual(label.get_path_effects(), [])

    def test_a_label_too_wide_for_every_gap_breaks_into_two_lines(self) -> None:
        # Gaps of about 25 mm between columns of markers: too narrow for the
        # 31 mm label on one line, wide enough for its 20 mm on two lines.
        markers = [(x, y) for x in (0.12, 0.473, 0.826) for y in (0.45, 0.55)]
        label, touching = _labelled_line(markers, y=0.5, label="memory budget 26.7 GB")
        self.assertEqual(label.get_text(), "memory budget\n26.7 GB")
        self.assertEqual(touching, 0)
        self.assertEqual(label.get_path_effects(), [])

    def test_a_covered_vertical_line_label_moves_down_its_line(self) -> None:
        along = np.linspace(0.6, 1.0, 40)
        markers = [(x, y) for y in along for x in (0.45, 0.55)]
        label, touching = _labelled_line(markers, x=0.5, label="tolerance")
        self.assertLessEqual(round(label.xy[1], 6), 0.6)
        self.assertEqual(label.xy[0], 0.5)
        self.assertEqual(touching, 0)

    def test_a_label_with_no_clear_place_gets_a_white_outline(self) -> None:
        markers = [(x, y) for x in np.linspace(0.0, 1.0, 200) for y in (0.45, 0.55)]
        label, touching = _labelled_line(markers, y=0.5, label="limit per call")
        self.assertGreater(touching, 0)
        self.assertNotEqual(label.get_path_effects(), [])

    def test_save_writes_three_formats_and_a_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            stem = Path(temporary) / "figure_test"
            with style.figure(89, 40) as fig:
                ax = fig.subplots()
                ax.plot([1, 2], [1, 2], color=style.ADAPTER["pictologics"].color)
                record = style.save(fig, stem, caption="Caption.", alt_text="Alt text.")
            self.assertEqual(record["size_mm"], [89.0, 40.0])
            for suffix in ("pdf", "svg", "png", "json"):
                self.assertTrue(stem.with_suffix("." + suffix).is_file())
            views = accessibility_views(
                stem.with_suffix(".png"), Path(temporary) / "views"
            )
            self.assertEqual(len(views), 4)


if __name__ == "__main__":
    unittest.main()
