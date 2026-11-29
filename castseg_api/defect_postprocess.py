# -*- coding: utf-8 -*-
"""
Connected-component post-processing for defects.

Algorithm:
1. Label the binary defect mask with connected-component analysis.
2. Take the currently unassigned largest component as a seed and build its
   initial bounding box.
3. Find every unassigned component that intersects the box:
   - if all of them lie inside the box, the box is unchanged;
   - if any component sticks out, grow the box to the union of their bounding boxes;
   - repeat step 3 until no new component inside the box still needs to be added.
4. Mark all components inside the box as assigned, then continue with the largest
   remaining component outside the boxes.
5. Small-box optimization: a box whose short side is below the reference side
   (1/10 of the image short side) is merged with its nearest box; if the distance
   exceeds 1/4 of the reference side, the box is instead expanded to the minimum
   side length and shifted to stay inside the image. Repeat until every box short
   side reaches the minimum.
6. Overlap removal: first try small translations to separate overlapping boxes
   (each box must still fully cover its own defects); when translation cannot
   resolve the overlap, merge the overlapping boxes into one region, cut it along
   the gaps between defects, and assign the parts, yielding boxes that neither
   overlap nor fall below the minimum side.
7. Output the whole-image defect ratio, plus x/y/w/h and the in-box defect area
   ratio for every box.

Notes:
- Coordinates are pixel coordinates: x/y is the top-left corner, w/h the size, and
  the box uses the half-open interval [x, x+w).
- 8-connectivity is used by default.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parent

MIN_BOX_SIDE_RATIO = 0.1
MAX_MERGE_DISTANCE_RATIO = 0.25


def connected_components(mask, connectivity=8):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"mask must be a 2-D array, got {mask.ndim} dimensions")

    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    areas = [0]
    bboxes = [(0, 0, 0, 0)]
    label_id = 0

    if connectivity == 8:
        neighbors = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        ]
    elif connectivity == 4:
        neighbors = [(-1, 0), (0, -1), (0, 1), (1, 0)]
    else:
        raise ValueError("connectivity must be 4 or 8")

    ys, xs = np.nonzero(mask)

    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if labels[start_y, start_x] != 0:
            continue

        label_id += 1
        labels[start_y, start_x] = label_id
        stack = [(start_y, start_x)]

        min_x = max_x = start_x
        min_y = max_y = start_y
        area = 0

        while stack:
            current_y, current_x = stack.pop()
            area += 1

            if current_x < min_x:
                min_x = current_x
            if current_x > max_x:
                max_x = current_x
            if current_y < min_y:
                min_y = current_y
            if current_y > max_y:
                max_y = current_y

            for delta_y, delta_x in neighbors:
                next_y = current_y + delta_y
                next_x = current_x + delta_x

                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and mask[next_y, next_x]
                    and labels[next_y, next_x] == 0
                ):
                    labels[next_y, next_x] = label_id
                    stack.append((next_y, next_x))

        areas.append(area)
        bboxes.append((min_x, min_y, max_x + 1, max_y + 1))

    return (
        labels,
        np.asarray(areas, dtype=np.int64),
        np.asarray(bboxes, dtype=np.int64),
    )


def _box_edges(box):
    return box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"]


def _box_distance(box_a, box_b):
    """Minimum gap between two axis-aligned rectangles (0 when they touch or intersect)."""
    ax0, ay0, ax1, ay1 = _box_edges(box_a)
    bx0, by0, bx1, by1 = _box_edges(box_b)

    gap_x = max(0, max(ax0 - bx1, bx0 - ax1))
    gap_y = max(0, max(ay0 - by1, by0 - ay1))
    return math.hypot(gap_x, gap_y)


def _refresh_box(box, x0, y0, x1, y1, mask, labels):
    """Update box coordinates and statistics for a new rectangle range."""
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    box_width = x1 - x0
    box_height = y1 - y0
    box_area = int(box_width * box_height)

    region = mask[y0:y1, x0:x1]
    defect_pixels = int(region.sum())
    defect_ratio = defect_pixels / box_area * 100.0 if box_area else 0.0

    labels_in_box = np.unique(labels[y0:y1, x0:x1])
    component_ids = sorted(int(label) for label in labels_in_box if label != 0)

    box["x"] = x0
    box["y"] = y0
    box["w"] = int(box_width)
    box["h"] = int(box_height)
    box["box_area"] = box_area
    box["defect_pixels"] = defect_pixels
    box["defect_ratio"] = round(defect_ratio, 6)
    box["component_count"] = len(component_ids)
    box["component_ids"] = component_ids
    return box


def _expand_box(x0, y0, x1, y1, min_side, width, height):
    """Expand a rectangle to the minimum side length, shifting it back inside the image if needed."""
    if x1 - x0 < min_side:
        center_x = (x0 + x1) / 2.0
        x0 = int(round(center_x - min_side / 2.0))
        x1 = x0 + min_side

    if y1 - y0 < min_side:
        center_y = (y0 + y1) / 2.0
        y0 = int(round(center_y - min_side / 2.0))
        y1 = y0 + min_side

    if x0 < 0:
        x1 -= x0
        x0 = 0
    if x1 > width:
        x0 -= x1 - width
        x1 = width

    if y0 < 0:
        y1 -= y0
        y0 = 0
    if y1 > height:
        y0 -= y1 - height
        y1 = height

    return max(0, x0), max(0, y0), min(width, x1), min(height, y1)


def optimize_small_boxes(boxes, mask, labels, width, height):
    """Iteratively handle small boxes: merge with the nearest box first, or expand to
    the minimum side length when the nearest box is too far away."""
    if not boxes:
        return boxes

    reference_side = float(min(width, height))
    min_side = max(1, int(math.ceil(reference_side * MIN_BOX_SIDE_RATIO)))
    max_merge_distance = reference_side * MAX_MERGE_DISTANCE_RATIO

    for _ in range(10000):
        small_indices = [
            index
            for index, box in enumerate(boxes)
            if min(box["w"], box["h"]) < min_side
        ]
        if not small_indices:
            break

        index = min(
            small_indices,
            key=lambda i: (min(boxes[i]["w"], boxes[i]["h"]), boxes[i]["box_area"]),
        )
        current = boxes[index]

        nearest_index = None
        nearest_distance = None
        for other_index, other in enumerate(boxes):
            if other_index == index:
                continue
            distance = _box_distance(current, other)
            if nearest_distance is None or distance < nearest_distance:
                nearest_distance = distance
                nearest_index = other_index

        if nearest_index is not None and nearest_distance <= max_merge_distance:
            other = boxes[nearest_index]
            x0 = min(current["x"], other["x"])
            y0 = min(current["y"], other["y"])
            x1 = max(current["x"] + current["w"], other["x"] + other["w"])
            y1 = max(current["y"] + current["h"], other["y"] + other["h"])

            merged = {}
            _refresh_box(merged, x0, y0, x1, y1, mask, labels)

            for remove_index in sorted((index, nearest_index), reverse=True):
                boxes.pop(remove_index)
            boxes.append(merged)
            continue

        x0, y0, x1, y1 = _box_edges(current)
        new_x0, new_y0, new_x1, new_y1 = _expand_box(
            x0, y0, x1, y1, min_side, width, height
        )
        if (new_x0, new_y0, new_x1, new_y1) == (x0, y0, x1, y1):
            break
        _refresh_box(current, new_x0, new_y0, new_x1, new_y1, mask, labels)

    return boxes


# ---------------------------------------------------------------------------
# Detection-box overlap removal
# 1. First try small translations to separate overlapping boxes (each box must
#    still fully cover its own defects after the shift);
# 2. When translation cannot resolve it, merge the overlapping cluster into one
#    region and cut it along the gaps between defects, producing boxes that do
#    not overlap and are not smaller than the minimum side.
# ---------------------------------------------------------------------------

def _rect_overlaps(rect_a, rect_b):
    return (
        min(rect_a[2], rect_b[2]) > max(rect_a[0], rect_b[0])
        and min(rect_a[3], rect_b[3]) > max(rect_a[1], rect_b[1])
    )


def _rect_contains(outer, inner):
    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and outer[2] >= inner[2]
        and outer[3] >= inner[3]
    )


def _overlap_pairs(boxes):
    rects = [_box_edges(box) for box in boxes]
    pairs = []
    for first in range(len(boxes)):
        for second in range(first + 1, len(boxes)):
            if _rect_overlaps(rects[first], rects[second]):
                pairs.append((first, second))
    return pairs


def _overlap_clusters(boxes, pairs):
    parent = list(range(len(boxes)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for first, second in pairs:
        root_first, root_second = find(first), find(second)
        if root_first != root_second:
            parent[root_second] = root_first

    groups = {}
    for index in range(len(boxes)):
        groups.setdefault(find(index), []).append(index)
    return [group for group in groups.values() if len(group) > 1]


def _component_rect(component_ids, component_bboxes):
    if not component_ids:
        return None
    labels = np.asarray(component_ids, dtype=np.int64)
    return (
        int(component_bboxes[labels, 0].min()),
        int(component_bboxes[labels, 1].min()),
        int(component_bboxes[labels, 2].max()),
        int(component_bboxes[labels, 3].max()),
    )


def _shift_box(boxes, mover_index, anchor_index, mask, labels, component_bboxes, width, height):
    """Try to shift the mover box away from the anchor box; return True on success."""
    mover = boxes[mover_index]
    mover_rect = _box_edges(mover)
    anchor_rect = _box_edges(boxes[anchor_index])
    component_rect = _component_rect(mover.get("component_ids"), component_bboxes)

    candidates = [
        (anchor_rect[0] - mover_rect[2], 0),
        (anchor_rect[2] - mover_rect[0], 0),
        (0, anchor_rect[1] - mover_rect[3]),
        (0, anchor_rect[3] - mover_rect[1]),
    ]
    candidates.sort(key=lambda shift: abs(shift[0]) + abs(shift[1]))

    for delta_x, delta_y in candidates:
        new_rect = (
            mover_rect[0] + delta_x,
            mover_rect[1] + delta_y,
            mover_rect[2] + delta_x,
            mover_rect[3] + delta_y,
        )
        if new_rect[0] < 0 or new_rect[1] < 0 or new_rect[2] > width or new_rect[3] > height:
            continue
        if component_rect is not None and not _rect_contains(new_rect, component_rect):
            continue
        if _rect_overlaps(new_rect, anchor_rect):
            continue

        conflict = False
        for other_index, other in enumerate(boxes):
            if other_index in (mover_index, anchor_index):
                continue
            if _rect_overlaps(new_rect, _box_edges(other)):
                conflict = True
                break
        if conflict:
            continue

        _refresh_box(mover, *new_rect, mask, labels)
        return True

    return False


def _separate_by_shifting(boxes, mask, labels, component_bboxes, width, height, max_rounds=40):
    """Keep attempting small shifts until no overlap can be resolved by translation."""
    for _ in range(max_rounds):
        pairs = _overlap_pairs(boxes)
        if not pairs:
            return

        shifted = False
        for first, second in pairs:
            if boxes[first]["box_area"] <= boxes[second]["box_area"]:
                mover_index, anchor_index = first, second
            else:
                mover_index, anchor_index = second, first

            if _shift_box(boxes, mover_index, anchor_index, mask, labels, component_bboxes, width, height):
                shifted = True
                break
            if _shift_box(boxes, anchor_index, mover_index, mask, labels, component_bboxes, width, height):
                shifted = True
                break

        if not shifted:
            return


def _axis_span(rect, axis):
    return (rect[axis], rect[axis + 2])


def _choose_cut(component_rects, axis, low, high):
    """Find a cut position in [low, high] that does not cross any defect bounding box."""
    if high <= low:
        return None

    spans = sorted((rect[axis], rect[axis + 2]) for rect in component_rects)
    merged = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    best = None
    for left_end, right_start in zip(merged, merged[1:]):
        gap_low = max(low, left_end[1])
        gap_high = min(high, right_start[0])
        if gap_low >= gap_high:
            continue
        gap_width = gap_high - gap_low
        if best is None or gap_width > best[0]:
            best = (gap_width, (gap_low + gap_high) // 2)

    if best is None:
        return None

    cut = best[1]
    left_indices = [i for i, rect in enumerate(component_rects) if rect[axis + 2] <= cut]
    right_indices = [i for i, rect in enumerate(component_rects) if rect[axis] >= cut]
    if not left_indices or not right_indices:
        return None
    return best[0], cut, left_indices, right_indices


def _rect_area(rect):
    return max(0, rect[2] - rect[0]) * max(0, rect[3] - rect[1])


def _split_region(region, component_rects, min_side, parts_target=1, depth=0):
    """Recursively cut a region along the gaps between defects, returning
    [(sub-region, defect boxes belonging to it)].

    parts_target is the desired number of parts (usually the number of boxes before
    merging), which keeps the result from becoming denser than the original boxes.
    """
    parts_target = max(1, int(parts_target))
    if len(component_rects) <= 1 or parts_target <= 1 or depth >= 12:
        return [(region, component_rects)]

    best = None
    for axis in (0, 1):
        low = region[axis] + min_side
        high = region[axis + 2] - min_side
        chosen = _choose_cut(component_rects, axis, low, high)
        if chosen is None:
            continue
        if best is None or chosen[0] > best[0]:
            best = (chosen[0], axis, chosen[1], chosen[2], chosen[3])

    if best is None:
        return [(region, component_rects)]

    _, axis, cut, left_indices, right_indices = best
    left_region = list(region)
    left_region[axis + 2] = cut
    right_region = list(region)
    right_region[axis] = cut

    left_component_rects = [component_rects[i] for i in left_indices]
    right_component_rects = [component_rects[i] for i in right_indices]

    left_mass = sum(_rect_area(rect) for rect in left_component_rects)
    right_mass = sum(_rect_area(rect) for rect in right_component_rects)
    total_mass = left_mass + right_mass
    if total_mass > 0:
        left_target = int(round(parts_target * left_mass / total_mass))
    else:
        left_target = parts_target // 2
    left_target = max(1, min(left_target, parts_target - 1, len(left_component_rects)))
    right_target = max(1, min(parts_target - left_target, len(right_component_rects)))

    return (
        _split_region(
            left_region, left_component_rects, min_side, left_target, depth + 1
        )
        + _split_region(
            right_region, right_component_rects, min_side, right_target, depth + 1
        )
    )


def _fit_inside(x0, y0, x1, y1, cell, min_side):
    """Expand a rectangle to the minimum side length without leaving its cell."""
    cell_x0, cell_y0, cell_x1, cell_y1 = cell

    if x1 - x0 < min_side:
        center_x = (x0 + x1) / 2.0
        x0 = int(round(center_x - min_side / 2.0))
        x1 = x0 + min_side
        if x0 < cell_x0:
            x1 += cell_x0 - x0
            x0 = cell_x0
        if x1 > cell_x1:
            x0 -= x1 - cell_x1
            x1 = cell_x1

    if y1 - y0 < min_side:
        center_y = (y0 + y1) / 2.0
        y0 = int(round(center_y - min_side / 2.0))
        y1 = y0 + min_side
        if y0 < cell_y0:
            y1 += cell_y0 - y0
            y0 = cell_y0
        if y1 > cell_y1:
            y0 -= y1 - cell_y1
            y1 = cell_y1

    return x0, y0, x1, y1


def _fit_rects_to_components(part_regions, min_side):
    """Tighten every cut region to its defect bounding box while keeping the minimum side."""
    rects = []
    for region, component_rects in part_regions:
        if component_rects:
            x0 = min(rect[0] for rect in component_rects)
            y0 = min(rect[1] for rect in component_rects)
            x1 = max(rect[2] for rect in component_rects)
            y1 = max(rect[3] for rect in component_rects)
        else:
            x0, y0, x1, y1 = region
        rects.append(_fit_inside(x0, y0, x1, y1, region, min_side))
    return rects


def resolve_box_overlaps(boxes, mask, labels, component_bboxes, width, height, min_side):
    """Remove box overlaps: prefer shifting boxes apart, otherwise merge and cut
    along the gaps between defects."""
    if len(boxes) < 2:
        return boxes

    _separate_by_shifting(boxes, mask, labels, component_bboxes, width, height)

    for _ in range(400):
        pairs = _overlap_pairs(boxes)
        if not pairs:
            break

        clusters = _overlap_clusters(boxes, pairs)
        if not clusters:
            break

        cluster = max(clusters, key=len)
        cluster_rects = [_box_edges(boxes[index]) for index in cluster]
        merged_rect = (
            min(rect[0] for rect in cluster_rects),
            min(rect[1] for rect in cluster_rects),
            max(rect[2] for rect in cluster_rects),
            max(rect[3] for rect in cluster_rects),
        )

        component_ids = sorted(
            {label for index in cluster for label in boxes[index]["component_ids"]}
        )
        component_rects = [_component_rect([label], component_bboxes) for label in component_ids]
        component_rects = [rect for rect in component_rects if rect is not None]

        part_regions = _split_region(
            merged_rect, component_rects, min_side, parts_target=len(cluster)
        )
        new_rects = _fit_rects_to_components(part_regions, min_side)

        new_boxes = []
        for rect in new_rects:
            box = {}
            _refresh_box(box, *rect, mask, labels)
            new_boxes.append(box)

        for remove_index in sorted(cluster, reverse=True):
            boxes.pop(remove_index)
        boxes.extend(new_boxes)

    return boxes


def postprocess_defect_mask(mask, connectivity=8):
    mask = np.asarray(mask, dtype=bool)
    height, width = mask.shape

    labels, areas, bboxes = connected_components(mask, connectivity=connectivity)
    component_count = len(areas) - 1

    total_pixels = int(height * width)
    total_defect_pixels = int(mask.sum())
    image_defect_ratio = total_defect_pixels / total_pixels * 100.0 if total_pixels else 0.0

    boxes = []
    if component_count == 0:
        return {
            "image_size": {"width": int(width), "height": int(height)},
            "image_pixels": total_pixels,
            "total_defect_pixels": total_defect_pixels,
            "image_defect_ratio": round(image_defect_ratio, 6),
            "component_count": 0,
            "box_count": 0,
            "boxes": [],
        }

    assigned = np.zeros(component_count + 1, dtype=bool)
    component_order = np.argsort(areas[1:])[::-1] + 1

    for seed in component_order.tolist():
        if assigned[seed]:
            continue

        x0, y0, x1, y1 = bboxes[seed].tolist()
        included = {seed}

        while True:
            labels_in_box = np.unique(labels[y0:y1, x0:x1])
            new_labels = [
                int(label)
                for label in labels_in_box
                if label != 0 and int(label) not in included
            ]

            if not new_labels:
                break

            included.update(new_labels)
            included_array = np.fromiter(included, dtype=np.int64)

            new_x0 = int(bboxes[included_array, 0].min())
            new_y0 = int(bboxes[included_array, 1].min())
            new_x1 = int(bboxes[included_array, 2].max())
            new_y1 = int(bboxes[included_array, 3].max())

            if (new_x0, new_y0, new_x1, new_y1) == (x0, y0, x1, y1):
                break

            x0, y0, x1, y1 = new_x0, new_y0, new_x1, new_y1

        for label in included:
            assigned[label] = True

        box_width = x1 - x0
        box_height = y1 - y0
        box_area = int(box_width * box_height)
        defect_pixels = int(mask[y0:y1, x0:x1].sum())
        defect_ratio = defect_pixels / box_area * 100.0 if box_area else 0.0

        boxes.append(
            {
                "x": int(x0),
                "y": int(y0),
                "w": int(box_width),
                "h": int(box_height),
                "box_area": box_area,
                "defect_pixels": defect_pixels,
                "defect_ratio": round(defect_ratio, 6),
                "component_count": len(included),
                "component_ids": sorted(int(label) for label in included),
            }
        )

    boxes = optimize_small_boxes(boxes, mask, labels, width, height)

    min_side = max(1, int(math.ceil(min(width, height) * MIN_BOX_SIDE_RATIO)))
    boxes = resolve_box_overlaps(boxes, mask, labels, bboxes, width, height, min_side)

    boxes.sort(key=lambda item: (-item["defect_pixels"], -item["box_area"]))

    return {
        "image_size": {"width": int(width), "height": int(height)},
        "image_pixels": total_pixels,
        "total_defect_pixels": total_defect_pixels,
        "image_defect_ratio": round(image_defect_ratio, 6),
        "component_count": int(component_count),
        "box_count": len(boxes),
        "boxes": boxes,
    }


def draw_boxes(image, boxes, color=(0, 255, 0), width=3, draw_text=True):
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)

    font = None
    if draw_text:
        for font_path in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arial.ttf"):
            try:
                font = ImageFont.truetype(font_path, 14)
                break
            except OSError:
                continue
        if font is None:
            font = ImageFont.load_default()

    for index, box in enumerate(boxes, start=1):
        x0 = box["x"]
        y0 = box["y"]
        x1 = box["x"] + box["w"] - 1
        y1 = box["y"] + box["h"] - 1

        draw.rectangle((x0, y0, x1, y1), outline=color, width=width)

        if draw_text:
            text = f"{index}: {box['defect_ratio']:.2f}%"
            text_bbox = draw.textbbox((0, 0), text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]

            text_x = min(max(x0 + 3, 0), max(canvas.width - text_width - 4, 0))
            text_y = y0 - text_height - 5
            if text_y < 0:
                text_y = y0 + 3

            draw.rectangle(
                (
                    text_x - 2,
                    text_y - 2,
                    text_x + text_width + 2,
                    text_y + text_height + 2,
                ),
                fill=(0, 0, 0),
            )
            draw.text((text_x, text_y), text, fill=color, font=font)

    return canvas


def load_mask(path, threshold=0.5):
    raw = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    if raw.max() > 1.0:
        raw = raw / 255.0
    return raw >= threshold


def main():
    parser = argparse.ArgumentParser(description="Defect connected-component post-processing")
    parser.add_argument("--mask", required=True, help="binary defect mask image")
    parser.add_argument("--image", default="", help="optional source image used to draw the boxes")
    parser.add_argument("--output-json", default=str(ROOT / "defect_postprocess.json"))
    parser.add_argument("--output-image", default=str(ROOT / "defect_postprocess.png"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--connectivity", type=int, choices=[4, 8], default=8)
    args = parser.parse_args()

    mask = load_mask(args.mask, threshold=args.threshold)
    result = postprocess_defect_mask(mask, connectivity=args.connectivity)

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)

    if args.image:
        with Image.open(args.image) as image:
            canvas = draw_boxes(image, result["boxes"])
        canvas.save(args.output_image)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("saved_json", output_json)
    if args.image:
        print("saved_image", args.output_image)


if __name__ == "__main__":
    main()
