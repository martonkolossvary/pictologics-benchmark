from __future__ import annotations

import unittest

from bench.figures import accuracy, style
from bench.figures.accuracy import Cell, Outcomes
from bench.figures.checks import check_figure


class ConformanceTextTests(unittest.TestCase):
    def test_failures_name_each_package_count_and_column(self) -> None:
        cells = {
            ("pictologics", "morphology"): Cell(25, 25, 25, 0),
            ("pyradiomics", "morphology"): Cell(25, 25, 24, 1),
            ("zrad", "histogram"): Cell(23, 23, 20, 3),
            ("zrad", "local_intensity"): Cell(2, 2, 1, 1),
        }
        names = accuracy._column_names(accuracy.IBSI1_FAMILIES, "ibsi1")
        self.assertEqual(
            accuracy._failures(cells, names),
            "PyRadiomics fails one check in Morphology; Z-Rad fails one check in "
            "Local intensity and three in Intensity histogram",
        )
        self.assertEqual(accuracy._failures({}, names), "no package fails a check")

    def test_the_bar_alt_text_counts_every_package(self) -> None:
        rows = [
            Outcomes("pictologics", "1", 169, 0, 0, 0),
            Outcomes("pyradiomics", "1", 107, 1, 61, 0),
            Outcomes("mirp", "1", 169, 0, 0, 0),
        ]
        text = accuracy._figure2_alt(rows)
        self.assertIn("for three software packages", text)
        self.assertIn(
            "Pictologics and MIRP pass all; PyRadiomics passes 107 and does not "
            "support 61.",
            text,
        )

    def test_a_not_evaluated_segment_gets_a_key_entry_and_a_caption(self) -> None:
        complete = [Outcomes("pictologics", "1", 169, 0, 0, 0)]
        missing = [Outcomes("pictologics", "1", 160, 0, 0, 9)]
        self.assertNotIn("not_evaluated", accuracy._outcome_keys(complete))
        self.assertEqual(accuracy._outcome_keys(complete, missing)[-1], "not_evaluated")
        self.assertNotIn(
            "(NE)", accuracy._segment_key(accuracy._outcome_keys(complete))
        )
        self.assertIn(
            "plain light grey (NE), not evaluated",
            accuracy._segment_key(accuracy._outcome_keys(missing)),
        )

    def test_each_part_that_did_not_pass_gets_a_line_of_its_own(self) -> None:
        self.assertEqual(
            accuracy._cell_lines(Cell(25, 14, 13, 1)), ["13", "1 F", "11 NS"]
        )
        self.assertEqual(accuracy._cell_lines(Cell(18, 15, 15, 0)), ["15", "3 NS"])
        self.assertEqual(accuracy._cell_lines(Cell(2, 0, 0, 0)), ["NS"])
        versions = {"pictologics": "1.0.1", "pyradiomics": "3.1.0"}
        two_lines = {("pyradiomics", "intensity"): Cell(18, 15, 15, 0)}
        three_lines = {("pyradiomics", "morphology"): Cell(25, 14, 13, 1)}
        self.assertEqual(accuracy._matrix_extra_mm(two_lines, versions), 0.0)
        self.assertGreater(accuracy._matrix_extra_mm(three_lines, versions), 0.0)

    def test_a_narrow_cell_with_three_lines_passes_the_figure_checks(self) -> None:
        # Eleven IBSI 1 columns across 183 mm, as in the release figure.
        versions = {adapter: "1.0" for adapter in style.ADAPTER_ORDER}
        cells = {
            (adapter, key): Cell(25, 25, 25, 0)
            for adapter in versions
            for key, _ in accuracy.IBSI1_FAMILIES
        }
        cells[("pyradiomics", "morphology")] = Cell(25, 14, 13, 1)
        height = 80 + accuracy._matrix_extra_mm(cells, versions)
        with style.figure(style.DOUBLE_COLUMN_MM, height, font_pt=8.5) as fig:
            ax = fig.subplots()
            accuracy.draw_matrix(
                ax, cells, accuracy.IBSI1_FAMILIES, versions, title="IBSI 1"
            )
            accuracy.matrix_legend(fig)
            self.assertEqual(check_figure(fig), [])

    def test_captions_name_each_outcome_by_pattern_or_number_first(self) -> None:
        bars = accuracy._segment_key(accuracy._outcome_keys([]))
        self.assertIn("solid dark without a letter, passed", bars)
        self.assertIn("cross-hatched mid-grey (F), failed", bars)
        matrix = accuracy._figure3_caption()
        self.assertIn("Each cell gives the number of passed", matrix)
        self.assertIn("The fill repeats the share passed", matrix)


if __name__ == "__main__":
    unittest.main()
