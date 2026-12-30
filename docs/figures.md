# Manuscript figures and tables

[`bench/figures`](../bench/figures) draws every manuscript figure and every
supplementary table. It reads finished outputs and never runs a library. It
opens the run ledgers read-only, so it also works during a timing run.

## Build the figures

```bash
poetry run python -m bench.figures.build \
  --output-dir <result-root>/<machine-id>/figures \
  --compliance-root <result-root>/<machine-id>/compliance \
  --workspace-root data/benchmark \
  --runs <result-root>/<machine-id>/pillar1_morphology \
         <result-root>/<machine-id>/pillar2_whole_anatomy \
         <result-root>/<machine-id>/pillar3_ibsi2_phase3
```

[`bench/figures/build.py`](../bench/figures/build.py) has these options:

| Option | Default | Use |
| --- | --- | --- |
| `--output-dir` | none (required) | Folder for the figures, tables and renders. |
| `--compliance-root` | `results/compliance` | Folder with `ibsi1`, `ibsi2-phase1` and `ibsi2-phase2`. The build reads the `report` folder of each. |
| `--workspace-root` | `data/benchmark` | Frozen benchmark workspace for Figures 1, S1 and S2. |
| `--contract` | `configs/benchmark/main.json` | Benchmark contract for Table S2. |
| `--runs` | none | Run folders of the three pillars. Without them, the build draws no timing figure. |
| `--synthetic-size` | `128` | Grid edge of the Pillar 1 and Pillar 2 rows in Figure 5. |

The build always needs the three compliance reports and the workspace. A
timing figure appears only when the run records hold its data. For example,
Figures 4, 6 and S6 need Pillar 2, S3 needs Pillar 1, and S4 needs Pillar 3.

The one-command runner [`bench/reproduce/stages.py`](../bench/reproduce/stages.py)
runs the build in its "Draw the figures" stage:

- It writes to `<result-root>/<machine-id>/figures`.
- A quick run writes to `<result-root>/<machine-id>/quick/figures` and uses `--synthetic-size 64`.
- The first stage of the runner checks for Arial. When Arial goes missing during the run, this stage draws no figure and prints a note.

Each run report of `bench.cli report` also draws the timing figures of its
run. [`bench/report.py`](../bench/report.py) calls the same functions. A
Pictologics-only run has no other library, so its reports have no ratio
figures (Figures 5 and S6) and no ratio tables.

The build writes these files:

```text
figures/
  <figure-id>.pdf  <figure-id>.svg  <figure-id>.png  <figure-id>.json
  tables/tableS1_ibsi1_coverage.csv ... tables/tableS5_loglog_slopes.csv
  tables/data_task_records.csv   every task record, with each timed call
  tables/data_cells.csv          one row per library, group and case: repeats, medians, memory, bounds
  tables/data_ratio_cases.csv    the Figure 5 ratio of every case, and its kind
  tables/data_ratio_summary.csv  the Figure 5 markers and lines
  accessibility/<figure-id>_greyscale.png
  accessibility/<figure-id>_deuteranopia.png
  accessibility/<figure-id>_protanopia.png
  accessibility/<figure-id>_tritanopia.png
  figures_manifest.json      the sidecar records of all figures
```

## Main figures

| Figure | File stem | Size (mm) | Data |
| --- | --- | --- | --- |
| 1 | `figure1_study_design` | 183 × 236 | Workspace: `workspace_manifest.json`, and the manifests and NIfTI files of `pillar1`, `pillar2_a1` and `ibsi2_phase3` |
| 2 | `figure2_conformance_outcomes` | 183 × 130 | `ibsi1/report/compliance_summary.csv`, `ibsi2-phase1/report/phase1_strict_3d_summary.csv`, `ibsi2-phase2/report/compliance_phase2_b_summary.csv` |
| 3 | `figure3_conformance_by_family` | 183 wide; 205 mm, plus one line in each row of a panel with a three-line cell | `ibsi1/report/compliance_by_family.csv`, `ibsi2-phase1/report/phase1_strict_3d_by_filter.csv`, `ibsi2-phase2/report/compliance_phase2_b_by_configuration.csv` |
| 4 | `figure4_runtime_scaling` | 183 × 165 | Pillar 2 run records |
| 5 | `figure5_runtime_ratio` | 183 wide; 30 mm plus 5.2 mm for each row | Run records of all three pillars |
| 6 | `figure6_memory_scaling` | 183 × 165 | Pillar 2 run records |

[`design.py`](../bench/figures/design.py) draws Figure 1.
[`accuracy.py`](../bench/figures/accuracy.py) draws Figures 2 and 3.
[`performance.py`](../bench/figures/performance.py) draws Figures 4 to 6.

### Figure 1: study design

- **a.** The four tumour masks M1 to M4 on one synthetic CT scene, at the 256³ grid with reference noise.
- **b.** The M1 crop at the three noise levels.
- **c.** The Pillar 2 whole-anatomy mask A1.
- **d.** Patient STS 001 of Pillar 3 in CT, MRI and PET.
- **e.** The three stored inputs of one case: the raw image, the FBN32 levels and the IVH grid.
- **f.** Image voxels T and ROI voxels R against the grid edge, from 32 to 512.
- **g.** The timing steps of one task.
- **h.** The task inventory from `workspace_manifest.json`.

The CT window is level 40 HU and width 400 HU. MRI and PET use the 1st to
99th percentile of the slice. Images use the radiological convention.

### Figure 2: conformance outcomes

- Three panels of horizontal stacked bars, with one bar for each library.
- **a.** IBSI 1, 169 standardized checks. **b.** IBSI 2 Phase 1, 24 standardized 3D response maps. **c.** IBSI 2 Phase 2, 161 standardized configuration-B checks.
- Each bar goes from 0 to 100% of the fixed denominator.
- The segments are passed, failed (F), not supported (NS) and not evaluated (NE). NE counts missing, non-finite and ambiguous IBSI 1 values.
- A passed segment of 12% or more shows its count inside. The text at the bar end gives passed / total, then the count and letter of each other segment. Thus no text sits on a hatch.
- A bar fills 80% of its row, so the count inside it keeps 0.5 pt clear of the outline.
- The row labels give the library name and version.

### Figure 3: conformance by family

- Three matrices. **a.** IBSI 1, 11 Table 2 families. **b.** Phase 1, seven 3D filter families. **c.** Phase 2, the nine published B configurations.
- Each cell shows the passed count. Below it, the failures ("n F") and the unsupported checks ("n NS") each take a line of their own, because "1 F, 11 NS" on one line is wider than a cell of the 11 IBSI 1 columns.
- A panel with a three-line cell is one line taller in every row. Thus the figure is 205 mm tall without such a cell and about 223 mm with one in panel a.
- Each column header gives the family and its denominator, for example "n = 25".
- In panel c, a dagger marks `5.B`. This configuration averages 2D Gabor responses over three orthogonal planes.

### Figure 4: runtime scaling

- Pillar 2, mask A1. Six group panels and one key panel.
- x: ROI voxels R, log scale. y: wall time per call, log scale, with the same range in every panel.
- Large marker: the median of the three process medians, joined by the library line. Small points: the three process medians.
- The median appears only when all three repeats are measured. Otherwise, open markers show the measured repeats.
- A timeout appears as an open marker at its lower bound, with an up arrow.
- A strip above each panel gives a letter for each other outcome. "Not implemented" fills the strip row of a library without the group.
- A labelled line marks the time limit per call. A label row above the axes gives the grid edge.

### Figure 5: runtime relative to Pictologics

- One panel for each group. One row for each library and data set.
- Data sets: Pillar 1 at the synthetic size, one row for each noise level; Pillar 2 at the synthetic size; and Pillar 3 CT, MRI and PET. The noise levels are paired, not replicates, so the figure never pools them.
- Each case gives the ratio of the library median to the Pictologics median.
- Marker: the geometric mean of the ratios.
- Line for Pillar 1 and Pillar 2: the range over the cases. The four masks of one noise level share one synthetic scene, so they are not independent cases.
- Line for Pillar 3: the 95% bootstrap interval over patients, from 2,000 resamples. With fewer than four patients, the line is the range.
- A timed-out case of the library adds its lower bound. The marker is then open, with "≥".
- A timed-out Pictologics case adds an upper bound. The marker is then open, with "≤". Thus a timeout counts the same way on both sides.
- A marker with both kinds of bound is open, without a sign.
- A case is not estimable (NE) when both tasks were censored, or when Pictologics stopped without a time bound (a memory stop). A row without a value shows its outcome letter.
- `data_ratio_cases.csv` gives the ratio and its kind (`point`, `lower_bound`, `upper_bound`, `not_estimable`, `no_package_value`) for every case.
- A reference line marks a ratio of 1.

### Figure 6: peak memory

- The same layout as Figure 4.
- y: the peak memory in use of the whole adapter process tree during the task, the median of three processes, in MB. This is the measure of the memory stop. A task too short for one memory sample uses its peak RSS.
- Each package prepares a different amount of data before its first call. Thus the increase over the worker-ready memory is not comparable across packages. `data_cells.csv` keeps it as `extra_memory_mb`, beside `calculation_peak_mb`.
- A labelled line marks the memory budget. The strip gives timeouts (T), memory stops (M) and preflight skips (P).

## Supplementary figures

| Figure | File stem | Size (mm) | Content | Data |
| --- | --- | --- | --- | --- |
| S1 | `figureS1_mask_set` | 183 × 225 | The five masks M1 to M4 and A1 at the 256³ grid, in axial, coronal and sagittal slices. Text gives R, bounding box, components, cavities and slices with ROI. | `pillar1` and `pillar2_a1` manifests and NIfTI files |
| S2 | `figureS2_noise_levels` | 183 × 190 | a: the M1 crop at five grids and three noise levels. b: mean voxels per FBN32 zone in M1 against grid edge. A hatched band and a line give the interquartile range and the median of the 153 clinical cases. | `texture_workload` in the `pillar1` and `ibsi2_phase3` manifests |
| S3 | `figureS3_mask_effect` | 183 wide; 20 mm plus 42 mm for each mask | Runtime of M2, M3 and M4 relative to M1 on the same scene, noise level and grid. Marker: geometric mean over the noise levels. Vertical line: range. | Pillar 1 records |
| S4 | `figureS4_patient_runtime` | 183 wide; 20 mm plus 40 mm for each group | Runtime per patient against R, for each group and modality. Points only. Open markers are timeouts at their lower bound. | Pillar 3 records |
| S5 | `figureS5_parallel_work` | 183 × 120 | CPU time divided by wall time against R. Lines mark one core and the logical core count, and the key names them. Open markers are calls below 10 ms. Only longer calls set the axis, so a short call above it sits at its top edge. | All records; core count from `run_spec.json` |
| S6 | `figureS6_ratio_by_size` | 183 × 120 | Runtime relative to Pictologics at every Pillar 2 grid. Vertical line: range of the three repeat ratios. | Pillar 2 records |
| S7 | `figureS7_outcome_map` | 183 wide; 30 mm plus 4.4 mm for each row | One tile for each library, group and grid edge, in Pillar 1 (pooled) and Pillar 2. | Pillar 1 and Pillar 2 records |
| S8 | `figureS8_fixed_costs` | 183 × 62 | Worker memory before the first call, load time and setup time. Small points: tasks. Large marker: median. | All measured tasks |
| S9 | `figureS9_error_relative_to_tolerance` | 183 × 84 | Error divided by tolerance for every evaluated check. a: Phase 1 3D maps. b: Phase 2 configuration B. | `ibsi2-phase1/report/phase1_detail.csv`, `ibsi2-phase2/report/compliance_detail.csv` |

[`design.py`](../bench/figures/design.py) draws S1 and S2.
[`performance.py`](../bench/figures/performance.py) draws S3 to S8.
[`accuracy.py`](../bench/figures/accuracy.py) draws S9.

Figure S9 uses a log x axis with a line at 1. Exact zeros cannot sit on a log
axis, so a column at the left counts them. A zero-tolerance check with a
positive error has no finite ratio, so the panel counts it at the right. No
value is clipped to a floor.

## Supplementary tables

| Table | File in `tables/` | Content | Data |
| --- | --- | --- | --- |
| S1 | `tableS1_ibsi1_coverage.csv` | IBSI 1 coverage for each library: version, finite definitions of 172, finite instances of 174, the 169 checks, evaluated and passed. | `ibsi1/report/compliance_summary.csv` |
| S2 | `tableS2_native_outputs_per_group.csv` | Native output count for each library and timed group. Runtime is never divided by these counts. | `adapter_inventories` in [`configs/benchmark/main.json`](../configs/benchmark/main.json) |
| S3 | `tableS3_ibsi1_failures.csv` | Every failed IBSI 1 check: library, feature, IBSI code, value, reference, tolerance and comparison error. | `ibsi1/report/compliance_detail.csv` |
| S4 | `tableS4_secondary_designs.csv` | The secondary designs: all 36 Phase 1 tests, the Phase 2 A pathway, the B pathway, and configurations 10 and 11. Columns: defined, supported, standardized, evaluated, passed. | `ibsi2-phase1/report/phase1_summary.csv`, `ibsi2-phase2/report/compliance_by_configuration.csv` |
| S5 | `tableS5_loglog_slopes.csv` | The slope b of log time against log R for each library and group, with a 95% interval: one fit on the sizes common to all libraries, and one fit that counts timeouts. | Pillar 2 records |

- Table S4 keeps "no reference" apart from "not supported". Configurations 10 and 11 have no published reference, so they cannot pass.
- Table S5 leaves out 32³, a coarse-grid point.
- The primary fit (`slope`) uses, for every library of a group, the same grids: the grids from 64³ where all libraries of the group have a complete median. A fit needs three grids or more. The interval uses the t distribution.
- The censored fit (`slope_censored`) uses every grid from 64³. A timeout counts as at least its time bound (a Tobit model on log time). Its interval is ± 1.96 standard errors from the numerical Hessian.
- A memory stop or a skip has no time bound, so it stays out of both fits. `n_timeouts` gives the timeouts in the censored fit.

## Community figure

[`bench/figures/community.py`](../bench/figures/community.py) draws
`figure_community_runtime_ratio` and `figure_community_pictologics_hardware`.
The build command does not run it. Run it when machines send their results:

```bash
poetry run python -m bench.figures.community \
  --submissions submissions --output-dir <folder>
```

`figure_community_runtime_ratio`:

- It reads the newest full-run package of each machine in `submissions/<machine-id>/<date>/`. Pictologics-only packages have no other library, so this figure leaves them out.
- Each machine gives its own ratios to Pictologics, on its own hardware. The figure never pools absolute times across machines.
- It uses Pillar 3 CT and the Figure 5 layout, with one row for each library and machine.

`figure_community_pictologics_hardware`:

- It reads the newest package of each machine of either kind: a full run or a Pictologics-only run (`<date>-pictologics`). It never reads a morphology split package (`<date>-morphology-split`), which times one group only.
- It shows the Pictologics wall time per call against the ROI voxels on Pillar 2, one panel for each feature group and one line for each machine. The key names each machine, its hardware, its platform and its kind of run.
- It shows absolute times machine by machine and never pools them.
- It also writes `table_community_pictologics_times.csv`, with one row for each machine, group and size.

The command prints each figure name with "drawn", or with "no packages with its data" when no package has the data of that figure.

## Compliance report figures

Each compliance report draws its own figures with the panel functions of
[`accuracy.py`](../bench/figures/accuracy.py). Thus each figure type has one
source.

| File stem | Size (mm) | Content |
| --- | --- | --- |
| `figure_conformance_outcomes` | 183 × 52 | The Figure 2 bars for one specification |
| `figure_conformance_by_family` | 183 × 80, taller with a three-line cell | The Figure 3 matrix for one specification |
| `figure_error_relative_to_tolerance` | 101.5 × 80 | The Figure S9 strip plot, for Phase 1 and Phase 2 only |

## Shared style

[`bench/figures/style.py`](../bench/figures/style.py) holds every shared
choice. No figure sets its own colours, names, fonts or sizes.

### Text, size and files

- **Font.** Arial. `require_font` stops the build when Arial is missing, so no figure changes its font silently. Before it stops, it makes matplotlib's cached font list again, so that it finds an Arial installed after the list was made.
- **Text size.** At least 8 pt at final size. `rc_params` rejects a smaller size. The conformance figures use 8.5 pt. The other figures use 8 pt.
- **Panel letters.** Bold lowercase letters, 2 pt larger than the body text. No other text is bold. In Figures 2 and 3 the letter stands on the line of the panel title, 8 pt to its left.
- **Width.** The style defines 89 mm for one column and 183 mm for two columns. Every manuscript figure uses 183 mm. The height fits the content.
- **Axes.** Lines of 0.8 pt, no top or right spine, white background.
- **Log axes.** Most log axes label only powers of ten. A narrow axis also labels 2 and 5, and a grid axis labels the grid edges.
- **Text colour.** Black, or dark grey `#404040` (10.4:1 on white). Text never uses a library colour.
- **Images.** Each image caption gives the window. Outlines are white under black, so they show on dark and bright tissue.

`style.save` writes each figure in four files:

1. a PDF with embedded TrueType fonts;
2. an SVG with editable text;
3. a PNG at 600 dpi;
4. a JSON sidecar with the figure ID, the file names, the size in mm, the caption, the alt text and the input checksums.

The save removes creation dates and software names from the file metadata.
Figures 1 to 3, S1, S2 and S9 record the SHA-256 of their input tables or
manifests. The timing figures read the run records and record no input
checksum.

### Libraries

| Order | Library | Colour | Contrast on white | Marker | Line | Hatch |
| ---: | --- | --- | ---: | --- | --- | --- |
| 1 | Pictologics | `#0072B2` | 5.19:1 | circle | solid | none |
| 2 | PyRadiomics | `#EE6677` | 3.09:1 | square | dashed | `//` |
| 3 | MIRP | `#009E73` | 3.42:1 | triangle | dotted | `\\` |
| 4 | MEDimage | `#AA3377` | 6.09:1 | diamond | dash-dot | `xx` |
| 5 | Z-Rad | `#8C510A` | 6.37:1 | filled plus | long dash | `..` |

Every figure uses this order and these names.

### Outcomes

Outcome fills never use a library colour. Every fill has a black outline of
0.8 pt.

| Outcome | Code | Fill | Pattern | Text on fill |
| --- | --- | --- | --- | --- |
| Passed | none | `#252525` | none | white, 15.3:1 |
| Failed | F | `#858585` | `xx` in black | black, 5.7:1 |
| Not supported | NS | white | `//` in `#737373` | black |
| Not evaluated | NE | `#D9D9D9` | none | black, 14.9:1 |

The passed and failed fills differ by 4.15:1. The matrices of Figure 3 and of
the reports use four steps:

| Cell | Fill | Text |
| --- | --- | --- |
| All checks passed | `#252525` | white |
| 50 to 99% passed | `#858585` | black |
| Below 50% passed | white | black |
| Not supported (no check evaluated) | white with `//` hatch | black "NS" |

The timing figures use letters for an outcome without a value:

| Letter | Meaning |
| --- | --- |
| T | timed out |
| M | memory stop |
| P | memory preflight skip |
| S | skipped because of a stop in the same branch |
| U | not implemented |
| F | failed |
| NE | not estimable (Figure 5): the Pictologics task was censored |

No censored task receives a value. The tiles of Figure S7 also have their own
fill and hatch for each letter:

- A hatched tile has a plain band, as tall as the tile, behind its letter. Thus no hatch line ends next to the letter.
- When only some tasks of a tile were measured, a black bar along the bottom of the tile gives the measured share. The letter gives the most common outcome of the other tasks.
- At the ten grid sizes of the release a tile is about 6 mm wide. Text such as `S 16` or 16/36 is too wide for it, so `data_cells.csv` gives the counts.
- When all tiles of a panel hold the same number of tasks, the panel title gives it: 36 in Pillar 1 and 3 in Pillar 2.

### Reference lines and regions

- Reference lines are 0.8 pt solid `#404040`. They never use a library line style.
- A direct text label names each reference line, except the line at 1 in Figures 5 and S3 and the two lines of Figure S5. In Figure S5 many calls sit on the lines, so the key names them.
- A label starts below the right end of a horizontal line, or at the top of a vertical line. When `style.save` finds data marks, lines, arrows, a legend or other text under it, it moves the label along its line, to the other side of the line if needed, until the label is clear: 1 pt from every mark, line and text. If no place along the line is clear, the label is broken into two lines and tried again. If there is still no clear place, the label takes the place with the fewest marks under it and gets a white outline.
- A region is a hatched fill with an outline, never a tint alone. An example is the clinical band in Figure S2.

### Names

- Groups: Intensity, Local intensity, Morphology, Spatial morphology, Texture, IVH, in this order.
- Noise levels: Low noise (12 HU), Reference noise (20 HU), High noise (30 HU).
- Masks: M1 whole tumour, M2 doughnut, M3 spiculated, M4 multifocal, A1 whole anatomy.
- Modalities: CT, MRI, PET.
- Variables: T for image voxels, R for ROI voxels.

## Automatic checks

`style.save` first places the reference-line labels with
`place_reference_labels`, as described under "Reference lines and regions".
Then it calls `check_figure` from
[`bench/figures/checks.py`](../bench/figures/checks.py) before it writes a
file. A problem stops the save with an error. The check finds:

1. text smaller than 8 pt;
2. text that goes more than 1 pixel outside the figure;
3. text that overlaps other text by more than 1 pixel in both directions;
4. text in a cell, tile, bar or frame that comes closer than 0.5 pt to its border. The box is the smallest rectangle that holds the centre of the text. A plain box behind the text counts as part of the text. The 0.5 pt also covers the rounding of text widths at screen resolution, so text that passes does not touch the border in the 600 dpi PNG;
5. a data mark with less than 3:1 contrast on the axes background: a line, marker, bar, tile or region. A mark passes when any of its colours (fill, outline, line or hatch) reaches 3:1. Axes that show an image are left out, because their marks lie on the image, and so are colour scales.

The check ignores tick labels outside the axis range, because they are not
drawn. Apart from the placement of reference-line labels, it does not test
text against data marks. Look for these problems on the renders.

[`tests/test_figure_style.py`](../tests/test_figure_style.py) tests the style:

- each library has its own marker, line style, hatch and colour;
- each library colour has a contrast of 3:1 or more on white;
- each outcome text has a contrast of 4.5:1 or more on its fill;
- the passed and failed fills differ by 3:1 or more, and so do the failed fill and white;
- `rc_params` rejects text of 7 pt;
- `check_figure` finds small text, overlapping text, text that runs over the border of its cell, a mark too faint to see and a see-through line. A pale or see-through mark with a full outline passes, and so do marks on an image;
- `counted`, `listed` and `share` write counts and names as running text;
- a reference-line label stays at its usual place when that place is clear, moves along its line off markers that cover it, breaks into two lines when no gap is wide enough for one, and gets a white outline when no place is clear;
- `save` writes the four files, and `accessibility_views` writes the four renders.

[`tests/test_figures_accuracy.py`](../tests/test_figures_accuracy.py) tests the
conformance captions and alt texts, and that a three-line matrix cell passes
the checks in eleven columns.

## Accessibility

The figures follow Oxford University Press, *Making Figures Accessible*
(version 2, May 2024, journals edition), with one exception. The guide asks
for text of 12 to 14 pt in FS Me, Source Sans Pro or Open Sans. The figures
keep Arial at 8 pt or more at final size, as "Text, size and files" sets out.
The authors chose to keep this rule.

- **Libraries.** Identity never depends on colour alone. Each library has its own marker, line style and hatch. The bars and matrices also name it in the row label.
- **Greyscale.** Some library colours are almost equal in greyscale, down to 1.05:1. The other cues carry the identity.
- **Outcomes.** Each outcome has its own tone, pattern and letter code.
- **Contrast.** Text is black or `#404040`. Each data mark reaches 3:1 on its background, which the automatic check confirms. A see-through point keeps a full-colour outline (Figure S8), and the dividers of Figure 5 are `#8C8C8C` (3.4:1).
- **Text and patterns.** No text sits on a hatch without a plain box. The NS cells of Figure 3 and the "outside the timer" label of Figure 1g give the box 2 pt of padding, and the hatched S7 tiles have a plain band as tall as the tile. The hatched segments of Figure 2 carry no text.
- **Text in boxes.** Text stays 0.5 pt inside the border of its cell, tile or bar, which the automatic check confirms.
- **Marks at one place.** Timeout markers are hollow, so markers at the same bound do not hide each other, and their arrow starts at the marker. The medians of Figure S8 have a white ring, so they stand out from the points under them.
- **Keys.** A key lists only the marks that its figure draws. The key of Figure 4 explains the timeout marker and its arrow, and the key of Figure 6 the letter T. A strip row with no implemented size says "not implemented" in words, and the key then gives no U for it.
- **Captions.** A caption names each item by its pattern, letter or number first and its tone second, never by colour alone. For example, the Figure 2 caption names "cross-hatched mid-grey (F), failed".
- **Alt text.** The sidecar of each figure holds alt text written from the same data as the figure: the chart type, the groups and the main values. It is plain text of at most 100 words and ends with a period. Counts up to ten are words, except next to a larger count of the same kind, as in "1 of 24".

After the build draws all figures, `accessibility_views` writes four renders
of each PNG into `accessibility/`:

- a greyscale render, from the relative luminance in linear RGB;
- simulated deuteranopia, protanopia and tritanopia, from the matrices of Machado, Oliveira and Fernandes (2009) at severity 1.0.

Use the renders to make sure that each library and each outcome can still be
named.
