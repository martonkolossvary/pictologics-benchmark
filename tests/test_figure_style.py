from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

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
