"""Automatic layout and contrast checks and colour-vision renders for figures."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
from matplotlib import patheffects
from matplotlib.collections import Collection, PathCollection, QuadMesh
from matplotlib.colors import to_hex, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox

from bench.figures.style import MIN_FONT_PT, WHITE, contrast_ratio

# WCAG 2 non-text contrast: a data mark needs 3:1 on its background.
MIN_MARK_CONTRAST = 3.0
# The least space between a reference-line label and any mark, line or text.
LABEL_CLEARANCE_PT = 1.0
# The least space between text and the border of the box it sits in.  A text
# box holds little more than its letters, and the check measures at screen
# resolution: text that just fits here touches the border in the 600 dpi PNG.
BOX_CLEARANCE_PT = 0.5

# Machado, Oliveira and Fernandes (2009), severity 1.0, applied in linear RGB.
CVD_MATRICES = {
    "deuteranopia": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ]
    ),
    "protanopia": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ]
    ),
    "tritanopia": np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ]
    ),
}


def _undrawn_tick_labels(fig) -> set[int]:
    """Tick labels outside the axis range keep stale text but are not drawn."""

    hidden: set[int] = set()
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            slack = 1e-9 * max(abs(low), abs(high), 1e-300)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                location = tick.get_loc()
                if location is None or not low - slack <= location <= high + slack:
                    hidden.update({id(tick.label1), id(tick.label2)})
    return hidden


def _visible_texts(fig) -> list[Text]:
    hidden = _undrawn_tick_labels(fig)
    return [
        artist
        for artist in fig.findobj(Text)
        if artist.get_visible()
        and artist.get_text().strip()
        and id(artist) not in hidden
    ]


def _drawn(colour, alpha=None) -> tuple[float, float, float, float] | None:
    """The colour as drawn, or None when it draws nothing."""

    if isinstance(colour, str) and colour.lower() == "none":
        return None
    rgba = to_rgba(colour, alpha)
    return rgba if rgba[3] > 0 else None


def _mark_elements(artist) -> set[tuple]:
    """For each kind of element a data mark draws, the colours that draw it.

    A marker, bar or tile can be seen when any of its colours (fill, outline,
    line or hatch) stands out from the background.
    """

    if isinstance(artist, Line2D):
        if not len(artist.get_xdata()):
            return set()
        alpha = artist.get_alpha()
        colours = []
        if artist.get_linestyle() not in ("None", "", " ") and artist.get_linewidth():
            colours.append(_drawn(artist.get_color(), alpha))
        if artist.get_marker() not in (None, "None", "", " "):
            colours.append(_drawn(artist.get_markerfacecolor(), alpha))
            if artist.get_markeredgewidth():
                colours.append(_drawn(artist.get_markeredgecolor(), alpha))
        return {tuple(colour for colour in colours if colour)}
    if isinstance(artist, Collection):
        count = (
            len(artist.get_offsets())
            if isinstance(artist, PathCollection)
            else len(artist.get_paths())
        )
        if not count:
            return set()
        faces = [_drawn(tuple(colour)) for colour in artist.get_facecolors()]
        widths = list(artist.get_linewidths()) or [0.0]
        edges = [_drawn(tuple(colour)) for colour in artist.get_edgecolors()]
        elements = set()
        for index in range(min(count, max(len(faces), len(edges), 1))):
            colours = [faces[index % len(faces)]] if faces else []
            if edges and widths[index % len(widths)] > 0:
                colours.append(edges[index % len(edges)])
            elements.add(tuple(colour for colour in colours if colour))
        return elements
    if isinstance(artist, Patch):
        colours = [_drawn(artist.get_facecolor())]
        if artist.get_linewidth():
            colours.append(_drawn(artist.get_edgecolor()))
        if artist.get_hatch():
            hatch = artist.get_hatchcolor()
            colours.append(
                _drawn(artist.get_edgecolor() if str(hatch) == "edge" else hatch)
            )
        return {tuple(colour for colour in colours if colour)}
    return set()


def _over(colour, background) -> str:
    """A colour with alpha, as drawn over an opaque background."""

    *rgb, alpha = colour
    return to_hex(
        [alpha * value + (1 - alpha) * base for value, base in zip(rgb, background)]
    )


def _faint_marks(fig) -> list[str]:
    """Data marks with less than 3:1 contrast on their axes background.

    Lines, markers, bars, tiles and regions count.  Axes that show an image
    are left out, because their outlines and scale bars lie on the image, not
    on the background.  So are colour scales.
    """

    faint = []
    for ax in fig.get_axes():
        if ax.images:
            continue
        background = to_rgba(ax.get_facecolor())[:3]
        under = to_hex(background)
        for artist in [*ax.lines, *ax.collections, *ax.patches]:
            if not artist.get_visible() or isinstance(artist, QuadMesh):
                continue
            for colours in _mark_elements(artist):
                drawn = {_over(colour, background) for colour in colours}
                if drawn <= {under}:
                    # Drawn in the background colour only: a mask or a box
                    # behind text, not a mark.
                    continue
                best = max(contrast_ratio(colour, under) for colour in drawn)
                if best < MIN_MARK_CONTRAST:
                    name = artist.get_label()
                    name = "" if str(name).startswith("_") else f" {name!r}"
                    faint.append(
                        f"mark below {MIN_MARK_CONTRAST:g}:1 on its background: "
                        f"{type(artist).__name__}{name} in {', '.join(sorted(set(drawn)))} "
                        f"({best:.2f}:1)"
                    )
    return list(dict.fromkeys(faint))


def _boxes_crossed(fig, renderer) -> list[str]:
    """Text that sits in a box but runs over its border.

    The box is the smallest cell, tile, bar or frame that holds the centre of
    the text.  The text, with the plain box behind it if it has one, must stay
    0.5 pt inside the inner edge of the border, so that no border touches a
    letter.
    """

    crossed = []
    for text in _visible_texts(fig):
        ax = text.axes
        if ax is None:
            continue
        box = text.get_window_extent(renderer)
        backing = text.get_bbox_patch()
        if backing is not None:
            box = Bbox.union([box, backing.get_window_extent(renderer)])
        centre = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
        holders = [
            (patch, patch.get_window_extent(renderer))
            for patch in ax.patches
            if patch.get_visible() and isinstance(patch, (Rectangle, FancyBboxPatch))
        ]
        holders = [(patch, area) for patch, area in holders if area.contains(*centre)]
        if not holders:
            continue
        patch, area = min(
            holders, key=lambda holder: holder[1].width * holder[1].height
        )
        inner = area.padded(
            -renderer.points_to_pixels(patch.get_linewidth() / 2 + BOX_CLEARANCE_PT)
        )
        if (
            box.x0 < inner.x0
            or box.y0 < inner.y0
            or box.x1 > inner.x1
            or box.y1 > inner.y1
        ):
            label = text.get_text().strip().replace("\n", " ")[:40]
            crossed.append(f"text runs over the border of its box: {label!r}")
    return crossed


def check_figure(fig, *, min_font_pt: float = MIN_FONT_PT) -> list[str]:
    """Return text that is too small, leaves the figure, overlaps other text or
    runs over the border of its box, and data marks too faint to see on their
    background."""

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    problems: list[str] = []
    boxes = []
    for text in _visible_texts(fig):
        label = text.get_text().strip().replace("\n", " ")[:40]
        if text.get_fontsize() < min_font_pt - 1e-6:
            problems.append(f"text below {min_font_pt} pt: {label!r}")
        box = text.get_window_extent(renderer)
        if (
            box.x0 < bounds.x0 - 1
            or box.y0 < bounds.y0 - 1
            or box.x1 > bounds.x1 + 1
            or box.y1 > bounds.y1 + 1
        ):
            problems.append(f"text leaves the figure: {label!r}")
        boxes.append((label, box))
    for (first, a), (second, b) in combinations(boxes, 2):
        overlap_x = min(a.x1, b.x1) - max(a.x0, b.x0)
        overlap_y = min(a.y1, b.y1) - max(a.y0, b.y0)
        # One pixel of touching is allowed; real overlaps are larger.
        if overlap_x > 1 and overlap_y > 1:
            problems.append(f"text overlaps: {first!r} and {second!r}")
    return problems + _boxes_crossed(fig, renderer) + _faint_marks(fig)


def _marker_circles(ax, renderer) -> np.ndarray:
    """Centres and radii, in pixels, of the data markers drawn in ``ax``."""

    per_point = renderer.points_to_pixels(1.0)
    circles = []
    for collection in ax.collections:
        if not isinstance(collection, PathCollection) or not collection.get_visible():
            continue
        offsets = np.asarray(collection.get_offsets(), dtype=float).reshape(-1, 2)
        if not len(offsets):
            continue
        centres = collection.get_offset_transform().transform(offsets)
        sizes = collection.get_sizes()
        sizes = np.resize(sizes if len(sizes) else [36.0], len(centres))
        circles += [
            (x, y, np.sqrt(size) / 2 * per_point)
            for (x, y), size in zip(centres, sizes)
        ]
    for line in ax.lines:
        if line.get_visible() and line.get_marker() not in (None, "None", "", " "):
            centres = line.get_transform().transform(
                np.asarray(line.get_xydata(), dtype=float)
            )
            radius = line.get_markersize() / 2 * per_point
            circles += [(x, y, radius) for x, y in centres]
    array = np.asarray(circles, dtype=float).reshape(-1, 3)
    return array[np.isfinite(array).all(axis=1)]


def _drawn_lines(ax, own) -> list[np.ndarray]:
    """Vertices, in pixels, of every drawn line in ``ax`` but the label's own."""

    paths = []
    for line in ax.lines:
        if line is own or not line.get_visible():
            continue
        if line.get_linestyle() in ("None", "", " "):
            continue
        xy = line.get_transform().transform(np.asarray(line.get_xydata(), dtype=float))
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy) > 1:
            paths.append(xy)
    return paths


def _segment_meets_box(start, end, box) -> bool:
    """Liang-Barsky clipping: True when the segment passes through the box."""

    (x0, y0), (x1, y1) = start, end
    low, high = 0.0, 1.0
    for step, room in (
        (x0 - x1, x0 - box.x0),
        (x1 - x0, box.x1 - x0),
        (y0 - y1, y0 - box.y0),
        (y1 - y0, box.y1 - y0),
    ):
        if step == 0:
            if room < 0:
                return False
            continue
        bound = room / step
        if step < 0:
            low = max(low, bound)
        else:
            high = min(high, bound)
        if low > high:
            return False
    return True


def _covered(box, circles, paths, boxes) -> int:
    """Count the markers, lines and other boxes that the text box touches."""

    count = 0
    if len(circles):
        nearest_x = np.clip(circles[:, 0], box.x0, box.x1)
        nearest_y = np.clip(circles[:, 1], box.y0, box.y1)
        distance = (circles[:, 0] - nearest_x) ** 2 + (circles[:, 1] - nearest_y) ** 2
        count += int((distance < circles[:, 2] ** 2).sum())
    for xy in paths:
        count += any(_segment_meets_box(a, b, box) for a, b in zip(xy[:-1], xy[1:]))
    count += sum(
        min(box.x1, other.x1) > max(box.x0, other.x0)
        and min(box.y1, other.y1) > max(box.y0, other.y0)
        for other in boxes
    )
    return count


def _places(horizontal: bool):
    """Places for a line label, the usual one first: (anchor, offset, ha, va).

    The anchor is the position along the line as an axes fraction.  A label
    slides from the right end (or the top) of its line to the other end, on
    one side of the line and then on the other.
    """

    stops = [1.0 - 0.05 * index for index in range(20)]
    if horizontal:
        for stop in stops:
            yield stop, (-2, -2), "right", "top"
            yield stop, (-2, 2), "right", "bottom"
        yield 0.0, (2, -2), "left", "top"
        yield 0.0, (2, 2), "left", "bottom"
    else:
        for stop in stops:
            yield stop, (2, -2), "left", "top"
            yield stop, (-2, -2), "right", "top"
        yield 0.0, (2, 2), "left", "bottom"
        yield 0.0, (-2, 2), "right", "bottom"


def _two_lines(text: str) -> str | None:
    """The label broken at the space nearest its middle; None if it cannot be."""

    spaces = [index for index, char in enumerate(text) if char == " "]
    if not spaces or "\n" in text:
        return None
    middle = min(spaces, key=lambda index: abs(index - len(text) / 2))
    return text[:middle] + "\n" + text[middle + 1 :]


def _move(label, horizontal: bool, place) -> None:
    stop, offset, ha, va = place
    label.xy = (stop, label.xy[1]) if horizontal else (label.xy[0], stop)
    label.xyann = offset
    label.set_horizontalalignment(ha)
    label.set_verticalalignment(va)


def _best_place(label, horizontal: bool, area, obstacles, renderer):
    """The first clear place inside the axes, else the one that touches least.

    A clear place keeps the label 1 pt away from every obstacle, so that a
    label never seems to belong to a mark next to it.  Return (number
    touched, place), or None when no place fits in the axes.
    """

    clearance = renderer.points_to_pixels(LABEL_CLEARANCE_PT)
    best = None
    for place in _places(horizontal):
        _move(label, horizontal, place)
        box = label.get_window_extent(renderer)
        if (
            box.x0 < area.x0 - 1
            or box.x1 > area.x1 + 1
            or box.y0 < area.y0 - 1
            or box.y1 > area.y1 + 1
        ):
            continue
        covered = _covered(box.padded(clearance), *obstacles)
        if best is None or covered < best[0]:
            best = (covered, place)
        if covered == 0:
            break
    return best


def place_reference_labels(fig) -> None:
    """Move each reference-line label along its line to a place clear of data.

    A label stays at its usual place, the right end of the line (the top for a
    vertical line), when no marker, line, arrow, legend or other text covers
    it.  Otherwise it takes the first clear place along the line.  If no place
    is clear, the label is broken into two lines, which fit in more places,
    and tried again.  If there is still no clear place, it takes the place
    that touches the fewest and gets a white outline, so that it stays
    readable.
    """

    labels = [
        text
        for text in fig.findobj(Annotation)
        if getattr(text, "reference_line", None) is not None
    ]
    if not labels:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label in labels:
        ax = label.axes
        area = ax.get_window_extent(renderer)
        boxes = [
            text.get_window_extent(renderer)
            for text in _visible_texts(fig)
            if text is not label
        ]
        boxes += [
            text.arrow_patch.get_window_extent(renderer)
            for text in ax.texts
            if isinstance(text, Annotation) and text.arrow_patch is not None
        ]
        legend = ax.get_legend()
        if legend is not None and legend.get_visible():
            boxes.append(legend.get_window_extent(renderer))
        obstacles = (
            _marker_circles(ax, renderer),
            _drawn_lines(ax, label.reference_line),
            boxes,
        )
        ydata = label.reference_line.get_ydata()
        horizontal = ydata[0] == ydata[-1]
        one_line = label.get_text()
        best = None
        for text in (one_line, _two_lines(one_line)):
            if text is None:
                continue
            label.set_text(text)
            found = _best_place(label, horizontal, area, obstacles, renderer)
            # On a tie the label keeps one line.
            if found is not None and (best is None or found[0] < best[0]):
                best = (*found, text)
            if best is not None and best[0] == 0:
                break
        if best is None:
            # No place fits inside the axes: back to the usual place.
            label.set_text(one_line)
            _move(label, horizontal, next(_places(horizontal)))
            continue
        covered, place, text = best
        label.set_text(text)
        _move(label, horizontal, place)
        if covered:
            label.set_path_effects(
                [patheffects.withStroke(linewidth=2.5, foreground=WHITE)]
            )


def _to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _to_srgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)


def accessibility_views(png: Path, output_dir: Path) -> list[Path]:
    """Write greyscale and simulated colour-blind versions of a PNG for review."""

    import matplotlib.image as mpimg

    image = mpimg.imread(png)[..., :3].astype(float)
    linear = _to_linear(image)
    views = {
        "greyscale": np.repeat(
            (linear @ np.array([0.2126, 0.7152, 0.0722]))[..., None], 3, axis=2
        )
    }
    for name, matrix in CVD_MATRICES.items():
        views[name] = linear @ matrix.T
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, view in views.items():
        path = output_dir / f"{png.stem}_{name}.png"
        mpimg.imsave(path, _to_srgb(view))
        written.append(path)
    return written
