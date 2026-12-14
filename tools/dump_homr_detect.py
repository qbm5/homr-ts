"""
Dump every intermediate of homr 0.6.2 stage (b) — predictions -> detected
staffs (homr.main.detect_staffs_in_image) — for the TS port parity check
(scripts/homr-port/detect-check.ts).

Derived from homr (https://github.com/liebharc/homr), AGPL-3.0. Wraps (does
NOT copy or edit) homr/main.py, bounding_boxes.py, staff_detection.py,
note_detection.py, brace_dot_detection.py, bar_line_detection.py, model.py.

The REAL homr.main.detect_staffs_in_image runs once (CPU, fp32 segnet, no
cache, no debug); module attributes it calls are replaced at runtime with
recording wrappers (the installed package is not edited). Title OCR is stubbed
(detect_title returns an already-completed Future("")). ONE IMAGE PER PROCESS:
cv::theRNG state (cv2.fitEllipse) must start from its default state.

Usage (repo root):
    sidecar\\.venv\\Scripts\\python.exe sidecar\\tools\\dump_homr_detect.py <image> <outDir>
    sidecar\\.venv\\Scripts\\python.exe sidecar\\tools\\dump_homr_detect.py --fixtures <fixtureDir> <image>

Writes <outDir>/<stem>/meta.json, detect.json (compact) and raw uint8 arrays
(<name>.u8, row-major, shape in meta.json): in_original, in_preprocessed,
in_notehead, in_symbols, in_staff, in_clefs_keys, in_stems_rest (the
InputPredictions handed to stage (b)), bar_line_img, brace_dot_img.
Format: see the P3b SPEC "Dump format". Everything is serialized AT CAPTURE
TIME (later stages mutate objects); cross references are indices obtained
through id(obj) maps. Floats use json repr (exact); NaN/inf -> strings.
"""

from __future__ import annotations

import base64
import json
import math
import platform
import subprocess
import sys
import traceback
import zlib
from concurrent.futures import Future
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)

import homr.main as homr_main  # noqa: E402
from homr import bounding_boxes, brace_dot_detection, staff_detection  # noqa: E402
from homr.model import Note  # noqa: E402

FIND_CONTOURS_LABELS = ["notehead", "staff", "clefs_keys", "stems_rest", "bar_line_img", "brace_dot_img"]


# ------------------------------------------------------------ serialization


def f(x: Any) -> Any:
    """numpy/python scalar -> JSON-safe python value (NaN/inf as strings)."""
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "Infinity" if v > 0 else "-Infinity"
        return v
    if isinstance(x, (list, tuple)):
        return [f(i) for i in x]
    if isinstance(x, np.ndarray):
        return [f(i) for i in x.tolist()]
    return x


def flat(a: Any) -> list:
    """Flatten a (possibly nested / ragged) array-like into a flat python list."""
    if a is None:
        return []
    if isinstance(a, np.ndarray):
        return [f(i) for i in a.reshape(-1).tolist()]
    if isinstance(a, (list, tuple)):
        out: list = []
        for item in a:
            out.extend(flat(item))
        return out
    return [f(a)]


class IdMap:
    """id(obj) -> index; keeps the objects alive so ids are not reused."""

    def __init__(self, objs: list | None = None) -> None:
        self.objs: list = []
        self.idx: dict[int, int] = {}
        for o in objs or []:
            self.add(o)

    def add(self, o: Any) -> None:
        self.idx.setdefault(id(o), len(self.objs))
        self.objs.append(o)

    def get(self, o: Any) -> int | None:
        return self.idx.get(id(o))

    def need(self, o: Any, what: str) -> int:
        i = self.idx.get(id(o))
        if i is None:
            raise AssertionError(f"object not found in id map: {what}")
        return i


def rbox(b: Any) -> dict:
    return {
        "box": f([list(b.box[0]), list(b.box[1]), b.box[2]]),
        "polygon": flat(b.polygon),
        "contours": flat(b.contours),
        "id": f(b.debug_id),
    }


class Recorder:
    def __init__(self, out: Path) -> None:
        self.out = out
        self.arrays: dict[str, Any] = {}
        self.timings: dict[str, float] = {}
        self.detect: dict[str, Any] = {}
        self.err_stage: str | None = None
        self.contours_calls = 0
        self.keep: list = []  # keep referenced lists alive
        # identity maps
        self.noteheads = IdMap()
        self.stems = IdMap()
        self.bar_lines = IdMap()
        self.frags = IdMap()
        self.brace_dot = IdMap()
        self.anchors = IdMap()
        self.raw_staffs = IdMap()
        self.resampled = IdMap()
        self.sorted_staffs = IdMap()
        self.notes = IdMap()
        self.rcr_calls: list = []  # create_rotated_bounding_boxes results (main namespace)
        self.anchor_calls = 0
        self.counts: dict[str, int] = {}

    def save(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(np.asarray(arr))
        if a.dtype != np.uint8:
            if a.min() < 0 or a.max() > 255:
                raise ValueError(f"{name}: values out of uint8 range")
            a = a.astype(np.uint8)
        (self.out / f"{name}.u8").write_bytes(a.tobytes())
        self.arrays[name] = {"file": f"{name}.u8", "shape": list(a.shape), "dtype": "uint8"}

    # ---- structured serializers
    def segment(self, s: Any) -> dict:
        return {
            "id": f(s.debug_id),
            "frags": [self.frags.need(fr, "segment fragment") for fr in s.staff_fragments],
            "min_x": f(s.min_x),
            "max_x": f(s.max_x),
            "min_y": f(s.min_y),
            "max_y": f(s.max_y),
        }

    def anchor(self, a: Any) -> dict:
        return {
            "symbol": rbox(a.symbol),
            "staff_lines": [self.segment(s) for s in a.staff_lines],
            "unit_sizes": f(list(a.unit_sizes)),
            "average_unit_size": f(a.average_unit_size),
            "min_y": f(a.min_y),
            "max_y": f(a.max_y),
            "y_range": [int(a.y_range.start), int(a.y_range.stop)],
            "zone": [int(a.zone.start), int(a.zone.stop)],
        }

    def rawstaff(self, r: Any) -> dict:
        d = rbox(r)
        d.update(
            {
                "staff_id": f(r.staff_id),
                "lines": [self.segment(s) for s in r.lines],
                "anchors": [self.anchor(a) for a in r.anchors],
                "min_x": f(r.min_x),
                "max_x": f(r.max_x),
                "min_y": f(r.min_y),
                "max_y": f(r.max_y),
            }
        )
        return d

    def note(self, n: Any) -> dict:
        return {
            "box": rbox(n.box),
            "notehead_ref": self.noteheads.get(n.box),
            "position": f(n.position),
            "stem_ref": None if n.stem is None else self.stems.get(n.stem),
            "stem_direction": None if n.stem_direction is None else int(n.stem_direction.value),
            "has_dot": bool(n.has_dot),
            "center": f(list(n.center)),
        }

    def staff(self, s: Any) -> dict:
        symbols = []
        for sym in s.symbols:
            if isinstance(sym, Note):
                symbols.append(self.note(sym))
            else:
                symbols.append({"type": type(sym).__name__})
        return {
            "grid": [
                {
                    "x": f(p.x),
                    "y": f(list(p.y)),
                    "angle": f(p.angle),
                    "average_unit_size": f(p.average_unit_size),
                }
                for p in s.grid
            ],
            "min_x": f(s.min_x),
            "max_x": f(s.max_x),
            "min_y": f(s.min_y),
            "max_y": f(s.max_y),
            "average_unit_size": f(s.average_unit_size),
            "is_grandstaff": bool(s.is_grandstaff),
            "symbols": symbols,
        }


def install_wrappers(rec: Recorder, image: Path) -> None:
    stack: list[str] = []

    def timed(name: str, fn, post=None):
        def w(*a, **k):
            t = perf_counter()
            stack.append(name)
            try:
                r = fn(*a, **k)
                if post is not None:
                    post(r, *a, **k)
                return r
            except BaseException:
                if rec.err_stage is None:
                    rec.err_stage = name
                raise
            finally:
                stack.pop()
                rec.timings[name] = rec.timings.get(name, 0.0) + (perf_counter() - t) * 1000

        return w

    # ---- cv2 proxy in homr.bounding_boxes (findContours recording)
    orig_find = cv2.findContours

    class Cv2Proxy:
        def __getattr__(self, n):
            return getattr(cv2, n)

        def findContours(self, *a, **k):
            r = orig_find(*a, **k)
            contours = r[0]
            n = rec.contours_calls
            rec.contours_calls += 1
            label = FIND_CONTOURS_LABELS[n] if n < len(FIND_CONTOURS_LABELS) else f"extra_{n}"
            rec.detect.setdefault("find_contours", []).append(
                {"label": label, "contours": [flat(c) for c in contours]}
            )
            return r

    bounding_boxes.cv2 = Cv2Proxy()  # type: ignore[assignment]

    # ---- title OCR stub
    def detect_title_stub(debug, top_staff):
        fut: Future[str] = Future()
        fut.set_result("")
        return fut

    homr_main.detect_title = detect_title_stub

    # ---- stage (a) output = InputPredictions for stage (b)
    def post_load(r, *a, **k):
        preds = r[0]
        for key in ("original", "preprocessed", "notehead", "symbols", "staff", "clefs_keys", "stems_rest"):
            rec.save(f"in_{key}", getattr(preds, key))

    homr_main.load_and_preprocess_predictions = timed(
        "load_and_preprocess_predictions", homr_main.load_and_preprocess_predictions, post_load
    )

    # ---- prepare_* images
    homr_main.prepare_bar_line_image = timed(
        "prepare_bar_line_image",
        homr_main.prepare_bar_line_image,
        lambda r, *a, **k: rec.save("bar_line_img", r),
    )
    homr_main.prepare_brace_dot_image = timed(
        "prepare_brace_dot_image",
        homr_main.prepare_brace_dot_image,
        lambda r, *a, **k: rec.save("brace_dot_img", r),
    )

    # ---- create_rotated_bounding_boxes calls from main (5th = brace_dot)
    def post_rcr(r, *a, **k):
        rec.rcr_calls.append(r)
        if len(rec.rcr_calls) == 5:
            rec.brace_dot = IdMap(r)
            rec.detect["brace_dot"] = [rbox(b) for b in r]

    homr_main.create_rotated_bounding_boxes = timed(
        "create_rotated_bounding_boxes", homr_main.create_rotated_bounding_boxes, post_rcr
    )
    homr_main.create_bounding_ellipses = timed("create_bounding_ellipses", homr_main.create_bounding_ellipses)

    # ---- predict_symbols
    def post_predict(r, *a, **k):
        rec.noteheads = IdMap(r.noteheads)
        rec.stems = IdMap(r.stems_rest)
        rec.bar_lines = IdMap(r.bar_lines)
        rec.keep.append(r)
        rec.detect["predict_symbols"] = {
            "noteheads": [rbox(b) for b in r.noteheads],
            "staff_fragments": [rbox(b) for b in r.staff_fragments],
            "clefs_keys": [rbox(b) for b in r.clefs_keys],
            "stems_rest": [rbox(b) for b in r.stems_rest],
            "bar_lines": [rbox(b) for b in r.bar_lines],
        }

    homr_main.predict_symbols = timed("predict_symbols", homr_main.predict_symbols, post_predict)

    # ---- break_wide_fragments
    def post_break(r, *a, **k):
        rec.frags = IdMap(r)
        rec.detect["staff_fragments_broken"] = [rbox(b) for b in r]

    homr_main.break_wide_fragments = timed("break_wide_fragments", homr_main.break_wide_fragments, post_break)

    # ---- combine_noteheads_with_stems
    def post_combine(r, *a, **k):
        rec.keep.append(r)
        rec.detect["noteheads_with_stems"] = [
            {
                "notehead": rec.noteheads.need(n.notehead, "notehead"),
                "stem": None if n.stem is None else rec.stems.need(n.stem, "stem"),
                "direction": None if n.stem_direction is None else int(n.stem_direction.value),
            }
            for n in r
        ]
        rec.detect["_nws_heights"] = [n.notehead.size[1] for n in r]

    homr_main.combine_noteheads_with_stems = timed(
        "combine_noteheads_with_stems", homr_main.combine_noteheads_with_stems, post_combine
    )

    # ---- detect_bar_lines (unit_size == average_note_head_height)
    orig_dbl = homr_main.detect_bar_lines

    def detect_bar_lines(bar_lines, unit_size):
        r = orig_dbl(bar_lines, unit_size)
        rec.keep.extend([bar_lines, r])
        rec.detect["average_note_head_height"] = f(unit_size)
        recomputed = float(np.median(rec.detect["_nws_heights"]))
        assert recomputed == float(unit_size), f"average_note_head_height mismatch {recomputed} != {unit_size}"
        rec.detect["bar_lines_or_rests"] = [rec.bar_lines.need(b, "bar_lines_or_rests") for b in bar_lines]
        rec.detect["bar_line_boxes"] = [rec.bar_lines.need(b, "bar_line_boxes") for b in r]
        return r

    homr_main.detect_bar_lines = timed("detect_bar_lines", detect_bar_lines)

    # ---- detect_staff internals (patched in homr.staff_detection namespace)
    ds: dict[str, Any] = rec.detect.setdefault("detect_staff", {})
    anchor_keys = ["anchors_clefs", "anchors_other_clefs", "anchors_bars"]
    anchor_lists: list[list] = []

    orig_fsa = staff_detection.find_staff_anchors

    def find_staff_anchors(staff_lines, anchor_symbols, are_clefs=False):
        r = orig_fsa(staff_lines, anchor_symbols, are_clefs)
        n = rec.anchor_calls
        rec.anchor_calls += 1
        for a in r:
            rec.anchors.add(a)
        anchor_lists.append(r)
        rec.keep.append(r)
        if n < 3:
            ds[anchor_keys[n]] = [rec.anchor(a) for a in r]
        return r

    staff_detection.find_staff_anchors = timed("find_staff_anchors", find_staff_anchors)

    def post_other(r, *a, **k):
        ds["possible_other_clefs"] = [rbox(b) for b in r]

    staff_detection.predict_other_anchors_from_clefs = timed(
        "predict_other_anchors_from_clefs", staff_detection.predict_other_anchors_from_clefs, post_other
    )

    def post_filter_anchors(r, *a, **k):
        ds["anchors_filtered"] = [rec.anchors.need(x, "filtered anchor") for x in r]

    staff_detection.filter_unusual_anchors = timed(
        "filter_unusual_anchors", staff_detection.filter_unusual_anchors, post_filter_anchors
    )

    def post_raw(r, *a, **k):
        rec.raw_staffs = IdMap(r)
        rec.keep.append(r)
        ds["raw_staffs_with_duplicates"] = [rec.rawstaff(x) for x in r]

    staff_detection.find_raw_staffs_by_connecting_line_fragments = timed(
        "find_raw_staffs_by_connecting_line_fragments",
        staff_detection.find_raw_staffs_by_connecting_line_fragments,
        post_raw,
    )

    def post_dedupe(r, *a, **k):
        ds["raw_staffs"] = [rec.raw_staffs.need(x, "raw staff") for x in r]

    staff_detection.remove_duplicate_staffs = timed(
        "remove_duplicate_staffs", staff_detection.remove_duplicate_staffs, post_dedupe
    )

    def post_resample(r, *a, **k):
        rec.resampled = IdMap(r)
        rec.keep.append(r)
        ds["resampled"] = [rec.staff(x) for x in r]

    staff_detection.resample_staffs = timed("resample_staffs", staff_detection.resample_staffs, post_resample)

    def post_edge(r, *a, **k):
        ds["edge_filtered"] = [rec.resampled.need(x, "edge_filtered") for x in r]

    staff_detection.filter_edge_of_vision = timed(
        "filter_edge_of_vision", staff_detection.filter_edge_of_vision, post_edge
    )

    def post_sort(r, *a, **k):
        rec.sorted_staffs = IdMap(r)
        rec.keep.append(r)
        ds["sorted"] = [rec.resampled.need(x, "sorted") for x in r]

    staff_detection.sort_staffs_top_to_bottom = timed(
        "sort_staffs_top_to_bottom", staff_detection.sort_staffs_top_to_bottom, post_sort
    )

    def post_detect_staff(r, *a, **k):
        assert [id(x) for x in r] == [id(rec.resampled.objs[i]) for i in ds["sorted"]]

    homr_main.detect_staff = timed("detect_staff", homr_main.detect_staff, post_detect_staff)

    # ---- add_notes_to_staffs
    def post_notes(r, staffs, *a, **k):
        rec.notes = IdMap(r)
        rec.keep.append(r)
        rec.detect["notes"] = [rec.note(n) for n in r]
        rec.detect["staff_notes"] = [
            [rec.notes.need(s, "staff note") for s in st.symbols if isinstance(s, Note)] for st in staffs
        ]

    homr_main.add_notes_to_staffs = timed("add_notes_to_staffs", homr_main.add_notes_to_staffs, post_notes)

    # ---- brace/dot
    def post_tall(r, *a, **k):
        rec.detect["brace_dot_tall"] = [rec.brace_dot.need(x, "brace_dot_tall") for x in r]

    brace_dot_detection._filter_for_tall_elements = timed(
        "_filter_for_tall_elements", brace_dot_detection._filter_for_tall_elements, post_tall
    )

    def post_merge(r, *a, **k):
        rec.detect["multi_staffs_merged"] = [
            {
                "staffs": [rec.sorted_staffs.need(s, "multi staff member") for s in m.staffs],
                "connections": [rec.brace_dot.need(c, "multi connection") for c in m.connections],
            }
            for m in r
        ]

    brace_dot_detection._merge_multi_staff_if_they_share_a_staff = timed(
        "_merge_multi_staff_if_they_share_a_staff",
        brace_dot_detection._merge_multi_staff_if_they_share_a_staff,
        post_merge,
    )

    def post_braces(r, *a, **k):
        rec.keep.append(r)
        rec.counts["multi_staffs"] = len(r)
        rec.detect["multi_staffs"] = [
            {
                "staffs": [rec.staff(s) for s in m.staffs],
                "connections": [rec.brace_dot.need(c, "final connection") for c in m.connections],
            }
            for m in r
        ]

    homr_main.find_braces_brackets_and_grand_staff_lines = timed(
        "find_braces_brackets_and_grand_staff_lines",
        homr_main.find_braces_brackets_and_grand_staff_lines,
        post_braces,
    )


def dump(image: Path, out_root: Path) -> None:
    assert cv2.__version__ == "5.0.0", f"cv2 {cv2.__version__} != 5.0.0"
    out = out_root / image.stem
    out.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out)
    install_wrappers(rec, image)
    config = homr_main.ProcessingConfig(
        enable_debug=False,
        enable_cache=False,
        write_staff_positions=False,
        read_staff_positions=False,
        selected_staff=-1,
        use_gpu_inference=False,
    )
    error = None
    tb = None
    t0 = perf_counter()
    try:
        homr_main.detect_staffs_in_image(str(image), config)
    except BaseException as e:  # noqa: BLE001
        error = {"stage": rec.err_stage or "detect_staffs_in_image", "type": type(e).__name__, "message": str(e)}
        tb = traceback.format_exc()
    total = (perf_counter() - t0) * 1000

    d = rec.detect
    d.pop("_nws_heights", None)
    if not d.get("detect_staff"):
        d.pop("detect_staff", None)
    ps = d.get("predict_symbols", {})
    counts = {
        "noteheads": len(ps.get("noteheads", [])),
        "staff_fragments": len(ps.get("staff_fragments", [])),
        "clefs_keys": len(ps.get("clefs_keys", [])),
        "stems_rest": len(ps.get("stems_rest", [])),
        "bar_lines": len(ps.get("bar_lines", [])),
        "fragments_broken": len(d.get("staff_fragments_broken", [])),
        "noteheads_with_stems": len(d.get("noteheads_with_stems", [])),
        "bar_line_boxes": len(d.get("bar_line_boxes", [])),
        "anchors": len(rec.anchors.objs),
        "raw_staffs_with_duplicates": len(d.get("detect_staff", {}).get("raw_staffs_with_duplicates", [])),
        "resampled": len(d.get("detect_staff", {}).get("resampled", [])),
        "staffs": len(d.get("detect_staff", {}).get("sorted", [])),
        "brace_dot": len(d.get("brace_dot", [])),
        "notes": len(d.get("notes", [])),
        "multi_staffs": len(d.get("multi_staffs", [])),
    }
    (out / "detect.json").write_text(json.dumps(d, separators=(",", ":"), allow_nan=False))
    meta = {
        "image": str(image),
        "versions": {"python": platform.python_version(), "cv2": cv2.__version__, "numpy": np.__version__},
        "arrays": rec.arrays,
        "error": error,
        "traceback": tb,
        "timingsMs": {**rec.timings, "total": total},
        "counts": counts,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{image.name}: {total:.0f} ms, error={error} counts={counts} -> {out}")


# ---- fixture generators (merged from fixturegen/*.py)
# Each generator runs in a fresh subprocess (--one-fixture) so cv::theRNG starts from its default state.
# Bodies are the standalone generators wrapped in one function each (helpers stay local).

def _fixture_contours(fix_dir: Path, image_path: Path) -> None:
    """fixturegen/contours.py"""
    """Fixture generator for cv/contours.ts (cv2.findContours RETR_TREE + CHAIN_APPROX_SIMPLE)."""
    import base64, json, pathlib, sys, zlib
    import cv2
    import numpy as np


    def enc(a):
        a = np.ascontiguousarray(a)
        return {"shape": list(a.shape), "dtype": str(a.dtype),
                "zb64": base64.b64encode(zlib.compress(a.tobytes(), 9)).decode()}


    def case(name, mask, scale=1):
        """mask: 2D array; stored as uint8 (values kept as given, 0/1 or 0/255)."""
        m = np.ascontiguousarray(mask.astype(np.uint8))
        res = cv2.findContours(m.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        cs = res[0]
        lens = [int(c.shape[0]) for c in cs]
        flat = np.concatenate([c.reshape(-1, 2) for c in cs]).astype(np.int32) if cs else np.zeros((0, 2), np.int32)
        return {"name": name, "mask": enc(m), "lens": lens, "pts": enc(flat)}


    def ring(m, x0, y0, x1, y1, t=1, v=1):
        m[y0:y1 + 1, x0:x1 + 1] = v
        m[y0 + t:y1 + 1 - t, x0 + t:x1 + 1 - t] = 0


    def gen(fix_dir, image_path):
        rng = np.random.default_rng(12345)
        cases = []
        z = lambda h, w: np.zeros((h, w), np.uint8)

        cases.append(case("empty", z(7, 9)))
        cases.append(case("full", np.ones((6, 8), np.uint8)))
        cases.append(case("full255", np.full((5, 5), 255, np.uint8)))
        m = z(9, 11); m[4, 5] = 1; cases.append(case("single_center", m))
        for nm, (y, x) in {"tl": (0, 0), "tr": (0, 10), "bl": (8, 0), "br": (8, 10)}.items():
            m = z(9, 11); m[y, x] = 1; cases.append(case("single_corner_" + nm, m))
        m = z(9, 11); m[0, :] = 1; cases.append(case("edge_top_row", m))
        m = z(9, 11); m[-1, :] = 1; cases.append(case("edge_bottom_row", m))
        m = z(9, 11); m[:, 0] = 1; cases.append(case("edge_left_col", m))
        m = z(9, 11); m[:, -1] = 1; cases.append(case("edge_right_col", m))
        m = z(10, 12); m[0, 3:8] = 1; m[3:7, 0] = 1; m[9, 2:6] = 1; m[2:5, 11] = 1; m[5:8, 5:8] = 1
        cases.append(case("touch_all_edges", m))
        m = z(10, 12); ring(m, 0, 0, 11, 9, 1); cases.append(case("frame_border", m))
        m = z(10, 12); ring(m, 0, 0, 11, 9, 2); cases.append(case("frame_border_t2", m))
        m = z(25, 25); ring(m, 0, 0, 24, 24, 2); ring(m, 5, 5, 19, 19, 2); ring(m, 9, 9, 15, 15, 1); m[12, 12] = 1
        cases.append(case("nested_rings_3", m))
        m = z(31, 31); ring(m, 1, 1, 29, 29, 1); ring(m, 4, 4, 26, 26, 1); ring(m, 7, 7, 23, 23, 1); ring(m, 10, 10, 20, 20, 1)
        m[15, 15] = 1
        cases.append(case("nested_rings_4_island", m))
        m = z(20, 30); ring(m, 1, 1, 12, 17, 2)
        m[8, 6] = 1; m[5, 4] = 1; m[5, 5] = 1; m[12, 8:10] = 1
        ring(m, 15, 2, 28, 12, 1); m[6, 21] = 1; m[8, 22:25] = 1
        cases.append(case("holes_with_islands", m))
        m = z(12, 12); m[3, 3] = m[4, 4] = m[5, 5] = m[6, 6] = 1; cases.append(case("diag_down", m))
        m = z(12, 12); m[3, 8] = m[4, 7] = m[5, 6] = m[6, 5] = 1; cases.append(case("diag_up", m))
        m = z(12, 12); m[2, 2] = m[3, 3] = 1; m[3, 5] = m[4, 4] = 1; m[8, 8] = 1; m[9, 7] = 1
        cases.append(case("diag_only_pairs", m))
        m = z(10, 14); m[2, 1:12] = 1; cases.append(case("hline", m))
        m = z(14, 10); m[1:12, 3] = 1; cases.append(case("vline", m))
        m = z(10, 10); m[4, 4:7] = 1; m[3:6, 5] = 1; cases.append(case("plus", m))
        m = z(10, 10); ring(m, 1, 1, 7, 7, 1); m[4, 1] = 0; cases.append(case("ring_gap", m))
        m = z(10, 10); ring(m, 1, 1, 7, 7, 1); m[1, 1] = 0; m[7, 7] = 0; cases.append(case("ring_diag_gap", m))
        m = z(10, 10); m[1:8, 1:8] = 1; m[3, 3] = m[5, 5] = 0; m[3, 5] = 0; cases.append(case("blob_pin_holes", m))
        m = z(9, 9); m[1:8:2, 1:8] = 1; m[1:8, 1] = 1; cases.append(case("comb", m))
        m = z(9, 9); m[2:7, 2:7] = 1; m[3:6, 3:6] = 0; m[4, 4] = 1; cases.append(case("ring_island", m))
        m = z(9, 9); m[1:8, 1:8] = 1; m[2:7, 2:7] = 0; m[3, 3] = m[5, 5] = 1; m[2, 2] = 1  # island diag-touching ring
        cases.append(case("island_diag_touch_ring", m))
        m = z(12, 12); m[2:10, 2:10] = 1; m[3:9, 3:9] = 0; m[5, 4:8] = 1; m[4, 5] = 1
        cases.append(case("ring_cross", m))
        mm = z(12, 14); mm[2:5, 2:5] = 255; mm[7:10, 6:12] = 7; mm[2, 8] = 128
        cases.append(case("values_0_255_mixed", mm))
        # staff-like stripes with symbols
        m = z(40, 60)
        for yy in (8, 13, 18, 23, 28): m[yy, :] = 1
        m[5:31, 20] = 1; m[24:29, 14:20] = 1; m[10:14, 30:34] = 1; m[3:12, 40:42] = 1
        cases.append(case("staff_stripes", m))

        # randomised
        specs = [(16, 16, .5, 0), (24, 31, .35, 0), (40, 50, .6, 0), (30, 30, .2, 0), (64, 48, .5, 0), (50, 70, .15, 0),
                 (45, 45, .55, 3), (60, 60, .5, 3), (80, 80, .6, 5), (70, 90, .45, 3), (40, 40, .9, 0), (33, 17, .5, 0),
                 (1, 20, .5, 0), (20, 1, .5, 0), (2, 2, .5, 0), (3, 3, .6, 0), (50, 50, .7, 0)]
        for i, (h, w, d, k) in enumerate(specs):
            m = (rng.random((h, w)) < d).astype(np.uint8)
            if k:
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
                if i % 2:
                    m = cv2.dilate(m, np.ones((2, 2), np.uint8))
            cases.append(case(f"rand_{i}_{h}x{w}_d{d}_k{k}", m))
        # 255-valued random
        m = ((rng.random((36, 36)) < .5).astype(np.uint8)) * 255
        cases.append(case("rand_255", m))

        # real crops
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        H, W = img.shape
        for i, (fy, fx) in enumerate([(0.12, 0.2), (0.3, 0.5), (0.5, 0.35), (0.7, 0.6), (0.85, 0.15)]):
            y0, x0 = int(H * fy), int(W * fx)
            crop = img[y0:y0 + 100, x0:x0 + 100]
            m = (crop < 128).astype(np.uint8)
            cases.append(case(f"real_crop_{i}", m))
            if i == 1:
                cases.append(case("real_crop_1_open", cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))))

        out = pathlib.Path(fix_dir) / "contours.json"
        out.write_text(json.dumps({"cases": cases}, separators=(",", ":")))
        print(out, out.stat().st_size, "bytes", len(cases), "cases")
    gen(Path(fix_dir), Path(image_path))  # noqa: F821


def _fixture_rotated(fix_dir: Path, image_path: Path) -> None:
    """fixturegen/rotated.py"""
    """Fixture generator for cv/rotated.ts (minAreaRect, boxPoints, pointPolygonTest, rotatedRectangleIntersection)."""
    import base64
    import json
    import math
    import pathlib
    import sys
    import zlib

    import cv2
    import numpy as np


    def enc(a, dtype):
        a = np.ascontiguousarray(np.asarray(a, dtype=dtype))
        z = zlib.compress(a.tobytes(), 9)
        return {"shape": list(a.shape), "dtype": np.dtype(dtype).name, "zb64": base64.b64encode(z).decode()}


    def gen(fix_dir: pathlib.Path, image_path: pathlib.Path) -> None:
        rng = np.random.default_rng(20240607)
        out = {}

        # ---------------- minAreaRect ----------------
        pt_sets = []

        def add(p):
            pt_sets.append(np.asarray(p, dtype=np.int32).reshape(-1, 2))

        # hand-made edge cases
        add([[5, 7]])
        add([[5, 7], [5, 7]])
        add([[5, 7]] * 6)
        add([[0, 0], [10, 0]])
        add([[10, 0], [0, 0]])
        add([[0, 0], [0, 10]])
        add([[0, 10], [0, 0]])
        add([[0, 0], [10, 10]])
        add([[10, 10], [0, 0]])
        add([[0, 10], [10, 0]])
        add([[10, 0], [0, 10]])
        add([[0, 0], [7, 3]])
        add([[7, 3], [0, 0]])
        add([[0, 0], [3, -7]])
        add([[0, 0], [5, 5], [10, 10]])
        add([[10, 10], [5, 5], [0, 0]])
        add([[0, 0], [10, 0], [5, 0]])
        add([[0, 0], [0, 10], [0, 5], [0, 3]])
        add([[1, 1], [2, 3], [3, 5], [4, 7], [5, 9]])
        add([[3, 3], [3, 3], [3, 3], [9, 3]])
        add([[0, 0], [10, 0], [10, 10], [0, 10]])
        add([[0, 0], [0, 10], [10, 10], [10, 0]])
        add([[0, 0], [10, 0], [10, 0], [10, 10], [0, 10], [0, 0]])
        add([[0, 0], [10, 0], [0, 10]])
        add([[0, 0], [1, 0], [1, 1], [0, 1]])
        add([[0, 0], [100, 1], [101, 51], [1, 50]])
        add([[3000, 2999], [2999, 3000], [3000, 3000]])
        add([[0, 0], [3000, 3000], [0, 3000], [3000, 0]])
        add([[0, 0], [3000, 1], [1500, 2]])
        add([[0, 0], [0, 0], [5, 0], [5, 0]])
        add([[2, 0], [4, 2], [2, 4], [0, 2]])
        add([[0, 0], [4, 0], [4, 4], [0, 4], [2, 2], [2, 0], [4, 2]])
        add([[0, 0], [3, 1], [6, 2], [9, 3], [0, 1]])
        for n in (3, 4, 5, 8, 12, 20):  # regular-ish polygons / circles
            ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
            add(np.round(np.stack([50 + 30 * np.cos(ang), 50 + 20 * np.sin(ang)], 1)))

        # randomised
        def rnd(n, lo, hi):
            return rng.integers(lo, hi + 1, size=(n, 2))

        for _ in range(14):
            add(rnd(int(rng.integers(3, 12)), 0, 20))
        for _ in range(14):
            add(rnd(int(rng.integers(5, 60)), 0, 400))
        for _ in range(6):
            add(rnd(int(rng.integers(50, 201)), 0, 3000))
        for _ in range(10):  # clustered
            c = rng.integers(0, 3000, size=2)
            add(c + np.round(rng.normal(0, rng.choice([2, 10, 50]), size=(int(rng.integers(3, 80)), 2))))
        for _ in range(8):  # collinear (general slope)
            n = int(rng.integers(3, 25))
            d = rng.integers(-5, 6, size=2)
            if not d.any():
                d = np.array([1, 2])
            t = rng.integers(0, 40, size=(n, 1))
            add(rng.integers(0, 100, size=2) + t * d)
        for _ in range(10):  # duplicate-heavy
            base = rnd(int(rng.integers(2, 6)), 0, 30)
            add(base[rng.integers(0, len(base), size=int(rng.integers(5, 60)))])
        for _ in range(6):  # rotated thin rectangles sampled densely (stroke-like)
            a = rng.uniform(0, math.pi)
            L, W = rng.uniform(20, 300), rng.uniform(1, 6)
            n = int(rng.integers(20, 120))
            u = rng.uniform(-L / 2, L / 2, n)
            v = rng.uniform(-W / 2, W / 2, n)
            add(np.round(np.stack([400 + u * np.cos(a) - v * np.sin(a), 300 + u * np.sin(a) + v * np.cos(a)], 1)))
        for _ in range(4):  # axis-aligned stems
            x = int(rng.integers(0, 1000))
            y0 = int(rng.integers(0, 1000))
            h = int(rng.integers(10, 100))
            add([[x, y0], [x + 1, y0], [x + 1, y0 + h], [x, y0 + h]])

        # real contours
        try:
            img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            real = []
            if img is not None:
                H, W = img.shape
                for (y0, x0, hh, ww) in [(0, 0, 400, 500), (H // 3, W // 3, 300, 500), (H // 2, W // 4, 400, 600)]:
                    crop = img[y0:y0 + hh, x0:x0 + ww]
                    _, th = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
                    cs, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                    cs = [c for c in cs if 3 <= len(c) <= 150]
                    for i in rng.permutation(len(cs))[:5]:
                        real.append(cs[i][:, 0, :])
                    cs, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
                    cs = [c for c in cs if 10 <= len(c) <= 120]
                    for i in rng.permutation(len(cs))[:2]:
                        real.append(cs[i][:, 0, :])
            for r in real:
                add(r)
        except Exception as e:  # pragma: no cover
            print("real contours skipped:", e)

        pts_flat, off, res = [], [0], []
        for p in pt_sets:
            r = cv2.minAreaRect(p.reshape(-1, 1, 2))
            res.append([r[0][0], r[0][1], r[1][0], r[1][1], r[2]])
            pts_flat.append(p.reshape(-1))
            off.append(off[-1] + p.size)
        out["mar"] = {"pts": enc(np.concatenate(pts_flat), np.int32), "off": off, "out": enc(res, np.float32)}

        # ---------------- boxPoints ----------------
        rects = []
        specials = [0, 90, -45, 45, 89.99, -90, 180, -89.99, 270, -0.0, 30, 60, -30, 359.9, 1e-3]
        for a in specials:
            rects.append([10.5, 20.25, 7.0, 3.0, a])
            rects.append([100.0, 50.0, 30.5, 2.0, a])
        for _ in range(40):
            rects.append([rng.uniform(0, 3000), rng.uniform(0, 3000), rng.uniform(0, 300), rng.uniform(0, 300), rng.uniform(-180, 180)])
        for _ in range(20):
            a = rng.choice([-90, -89.99, 0, 45, -45, 89.99, 90, 180, -180])
            rects.append([float(rng.integers(0, 2000)) + 1 / 3, float(rng.integers(0, 2000)) + 0.1, float(rng.integers(1, 200)) + 0.7, float(rng.integers(1, 200)) + 0.3, a])
        for _ in range(14):  # boxes from minAreaRect (float32-valued)
            p = rnd(int(rng.integers(3, 40)), 0, 500).astype(np.int32)
            r = cv2.minAreaRect(p.reshape(-1, 1, 2))
            rects.append([r[0][0], r[0][1], r[1][0], r[1][1], r[2]])
        for _ in range(10):  # near-integer corner cases for truncation
            rects.append([float(rng.integers(5, 300)), float(rng.integers(5, 300)), float(rng.integers(1, 40)), float(rng.integers(1, 40)), float(rng.choice([0, 90, -90, 180]))])
        bp, bpi = [], []
        for r in rects:
            box = ((r[0], r[1]), (r[2], r[3]), r[4])
            p = cv2.boxPoints(box)
            bp.append(p.reshape(-1))
            bpi.append(p.astype(np.int64).reshape(-1))
        out["bp"] = {"in": enc(rects, np.float64), "out": enc(bp, np.float32), "outInt": enc(bpi, np.int32)}

        # ---------------- pointPolygonTest ----------------
        polys, kinds = [], []
        for i in range(24):  # box polygons via int64
            r = [rng.uniform(20, 300), rng.uniform(20, 300), rng.uniform(5, 80), rng.uniform(2, 60), rng.uniform(-90, 90)]
            if i % 4 == 0:
                r[4] = float(rng.choice([0, 90, -90, 45]))
            if i % 5 == 0:
                r[:4] = [float(round(v)) for v in r[:4]]
            polys.append(cv2.boxPoints(((r[0], r[1]), (r[2], r[3]), r[4])).astype(np.int64))
            kinds.append("i64")
        for i in range(6):  # axis aligned
            x, y = int(rng.integers(0, 100)), int(rng.integers(0, 100))
            polys.append(np.array([[x, y], [x + 8, y], [x + 8, y + 5], [x, y + 5]], dtype=np.int64))
            kinds.append("i64")
        for i in range(10):  # ellipse2Poly
            c = (int(rng.integers(20, 200)), int(rng.integers(20, 200)))
            ax = (int(rng.integers(3, 40)), int(rng.integers(2, 25)))
            polys.append(cv2.ellipse2Poly(c, ax, int(rng.integers(0, 180)), 0, 360, int(rng.choice([5, 15, 30, 60]))))
            kinds.append("ell")
        qpoly, qpts, qres = [], [], []
        for pi, poly in enumerate(polys):
            P = poly.astype(np.int64).reshape(-1, 2)
            n = len(P)
            qs = []
            for k in range(min(n, 6)):  # vertices (integral float)
                qs.append((float(P[k][0]), float(P[k][1])))
            for k in range(n):  # edge midpoints / thirds (integral when possible, else fractional)
                a, b = P[k], P[(k + 1) % n]
                for t in (0.5, 1 / 3):
                    qs.append((float(a[0] + (b[0] - a[0]) * t), float(a[1] + (b[1] - a[1]) * t)))
                d = b - a
                g = math.gcd(int(abs(d[0])), int(abs(d[1])))
                if g >= 2:
                    qs.append((float(a[0] + d[0] // g), float(a[1] + d[1] // g)))
                if len(qs) > 40:
                    break
            cx, cy = P[:, 0].mean(), P[:, 1].mean()
            qs.append((cx, cy))
            qs.append((float(round(cx)), float(round(cy))))
            for _ in range(8):  # random inside/outside, integral and fractional
                x = rng.uniform(P[:, 0].min() - 5, P[:, 0].max() + 5)
                y = rng.uniform(P[:, 1].min() - 5, P[:, 1].max() + 5)
                qs.append((x, y))
                qs.append((float(round(x)), float(round(y))))
            qs.append((float(P[:, 0].min() - 1), float(P[0][1])))
            qs.append((float(P[:, 0].max() + 1), float(P[0][1])))
            qs.append((float(P[0][0]) + 1e-9, float(P[0][1])))
            qs.append((float(P[0][0]) + 1e-6, float(P[0][1])))
            for q in qs:
                ph = poly if kinds[pi] == "ell" else poly
                qres.append(int(cv2.pointPolygonTest(ph, (float(q[0]), float(q[1])), False)))
                qpoly.append(pi)
                qpts.append(q)
        poff = [0]
        for p in polys:
            poff.append(poff[-1] + p.size)
        out["ppt"] = {
            "poly": enc(np.concatenate([p.reshape(-1) for p in polys]), np.int32), "off": poff,
            "qpoly": enc(qpoly, np.int32), "q": enc(qpts, np.float64), "res": enc(qres, np.int32),
        }

        # ---------------- rotatedRectangleIntersection ----------------
        pairs = []

        def R(cx, cy, w, h, a):
            return [float(cx), float(cy), float(w), float(h), float(a)]

        def corners(r):
            return cv2.boxPoints(((r[0], r[1]), (r[2], r[3]), r[4]))

        def rr():
            return R(rng.uniform(0, 400), rng.uniform(0, 400), rng.uniform(3, 80), rng.uniform(1, 40), rng.uniform(-90, 90))

        for _ in range(40):  # random partial/none
            a = rr()
            b = R(a[0] + rng.normal(0, 40), a[1] + rng.normal(0, 40), rng.uniform(3, 80), rng.uniform(1, 40), rng.uniform(-90, 90))
            pairs.append((a, b))
        for _ in range(20):  # axis-aligned, integer valued, overlapping/touching
            a = R(rng.integers(10, 60), rng.integers(10, 60), rng.integers(2, 30), rng.integers(2, 30), float(rng.choice([0, 90, -90])))
            b = R(rng.integers(10, 60), rng.integers(10, 60), rng.integers(2, 30), rng.integers(2, 30), float(rng.choice([0, 90, -90, 180])))
            pairs.append((a, b))
        for _ in range(10):  # identical
            a = rr()
            pairs.append((a, list(a)))
        for _ in range(14):  # identical + noise
            a = rr()
            e = float(rng.choice([1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]))
            b = [v + rng.normal(0, e) for v in a]
            pairs.append((a, b))
        for _ in range(8):  # same box, swapped dims / angle +-90 / +180 (different vertex order)
            a = rr()
            pairs.append((a, R(a[0], a[1], a[3], a[2], a[4] + 90)))
            pairs.append((a, R(a[0], a[1], a[2], a[3], a[4] + 180)))
        for _ in range(14):  # containment
            a = R(rng.uniform(50, 300), rng.uniform(50, 300), rng.uniform(20, 80), rng.uniform(10, 40), rng.uniform(-90, 90))
            f = rng.uniform(0.1, 0.9)
            b = R(a[0], a[1], a[2] * f, a[3] * f, a[4] + float(rng.choice([0, 0, 7, 30, 90])))
            pairs.append((a, b) if rng.random() < 0.5 else (b, a))
        for _ in range(10):  # same size, shifted along own axis (partial / touching)
            a = rr()
            th = math.radians(a[4])
            s = float(rng.choice([0.0, 0.5, 1.0, 1.0001, 0.9999, 2.0])) * a[2]
            b = R(a[0] + s * math.cos(th), a[1] + s * math.sin(th), a[2], a[3], a[4])
            pairs.append((a, b))
        for _ in range(16):  # touching edge exactly (in a's frame), plus near-miss gaps
            a = rr()
            th = math.radians(a[4])
            bw, bh = rng.uniform(3, 60), rng.uniform(2, 40)
            gap = float(rng.choice([0, 0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, -1e-4, -1e-3, 0.01, 0.1]))
            d = (a[2] + bw) / 2 + gap
            side = rng.integers(0, 2)
            ux, uy = (math.cos(th), math.sin(th)) if side == 0 else (-math.sin(th), math.cos(th))
            if side == 1:
                d = (a[3] + bh) / 2 + gap
            b = R(a[0] + d * ux, a[1] + d * uy, bw, bh, a[4])
            pairs.append((a, b))
        for _ in range(10):  # axis-aligned touching with integer coordinates
            a = R(20, 20, 10, 6, 0.0)
            for (dx, dy) in [(10, 0), (0, 6), (-10, 0), (0, -6), (10, 6), (9.999, 0), (10.001, 0), (5, 3)]:
                pairs.append((a, R(20 + dx, 20 + dy, 10, 6, float(rng.choice([0, 90, 180])))))
            break
        for _ in range(10):  # shared vertex
            a = rr()
            ca = corners(a)
            k = int(rng.integers(0, 4))
            b = rr()
            cb = corners(b)
            kb = int(rng.integers(0, 4))
            b[0] += float(ca[k][0] - cb[kb][0])
            b[1] += float(ca[k][1] - cb[kb][1])
            pairs.append((a, b))
        for _ in range(10):  # crossing plus (thin long over thin long)
            a = R(100, 100, 80, 2, float(rng.uniform(-90, 90)))
            b = R(100 + rng.normal(0, 3), 100 + rng.normal(0, 3), 70, 3, float(rng.uniform(-90, 90)))
            pairs.append((a, b))
        tiny = [R(10, 10, 0.5, 0.5, 0), R(10.2, 10.1, 0.4, 3, 30), R(10, 10, 0.001, 20, 45), R(10, 10, 20, 0.001, 45),
                R(10, 10, 0, 5, 0), R(10, 10, 5, 0, 0), R(10, 10, 0, 0, 0), R(10, 10, -3, 4, 0), R(10, 10, 4, -3, 0),
                R(10, 10, 1e-4, 1e-4, 10), R(10, 10, 3, 3, 0), R(10.5, 10.5, 1, 1, 45)]
        for i, a in enumerate(tiny):
            for b in tiny[i:]:
                pairs.append((a, b))
        for _ in range(14):  # minAreaRect-produced boxes of nearby random blobs (as homr does)
            base = rnd(1, 0, 100)[0]
            ps = []
            for _k in range(2):
                c = base + rng.integers(-15, 16, size=2)
                p = (c + rng.integers(-12, 13, size=(int(rng.integers(3, 12)), 2))).astype(np.int32)
                r = cv2.minAreaRect(p.reshape(-1, 1, 2))
                ps.append([r[0][0], r[0][1], r[1][0], r[1][1], r[2]])
            pairs.append((ps[0], ps[1]))
        for _ in range(8):  # large coordinates
            a = R(rng.uniform(2000, 3000), rng.uniform(2000, 3000), rng.uniform(100, 600), rng.uniform(2, 50), rng.uniform(-90, 90))
            b = R(a[0] + rng.normal(0, 100), a[1] + rng.normal(0, 30), rng.uniform(50, 500), rng.uniform(2, 50), rng.uniform(-90, 90))
            pairs.append((a, b))

        ins, flags = [], []
        for a, b in pairs:
            ra = ((a[0], a[1]), (a[2], a[3]), a[4])
            rb = ((b[0], b[1]), (b[2], b[3]), b[4])
            flags.append(int(cv2.rotatedRectangleIntersection(ra, rb)[0]))
            ins.append([float(v) for v in list(a) + list(b)])
        out["rri"] = {"in": enc(ins, np.float64), "flag": enc(flags, np.int32)}

        pathlib.Path(fix_dir).mkdir(parents=True, exist_ok=True)
        p = pathlib.Path(fix_dir) / "rotated.json"
        p.write_text(json.dumps(out, separators=(",", ":")))
        print("wrote", p, p.stat().st_size, "bytes;", {k: (len(v["off"]) - 1 if "off" in v else len(v["flag"]["shape"]) and v["flag"]["shape"][0]) for k, v in out.items() if k in ("mar", "rri")},
              "bp", len(rects), "ppt", len(qres), "flags", np.bincount(flags))
    gen(Path(fix_dir), Path(image_path))  # noqa: F821


def _fixture_ellipse(fix_dir: Path, image_path: Path) -> None:
    """fixturegen/ellipse.py"""
    """Fixture generator for cv/ellipse.ts: fitEllipse sequences (replayed with one CvRng) and ellipse2Poly."""
    import base64, json, pathlib, sys, zlib
    import cv2
    import numpy as np


    def _arr(a):
        a = np.ascontiguousarray(a)
        return {"shape": list(a.shape), "dtype": str(a.dtype),
                "zb64": base64.b64encode(zlib.compress(a.tobytes(), 9)).decode()}


    def gen(fix_dir: pathlib.Path, image_path: pathlib.Path) -> None:
        rng = np.random.default_rng(20260713)
        cases = []  # (kind, int32 (N,2) points)

        def add(kind, pts):
            cases.append((kind, np.asarray(pts, dtype=np.int32).reshape(-1, 2)))

        # (a) exactly five points: random, plus the first/last five of real contours (added below)
        for _ in range(40):
            add("five_random", rng.integers(0, 60, size=(5, 2)))
        for _ in range(10):
            t = np.sort(rng.uniform(0, 2 * np.pi, 5))
            add("five_ellipse", np.round(np.c_[30 + 14 * np.cos(t), 30 + 8 * np.sin(t)]))

        # (b) real contours
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        real = []
        H, W = img.shape
        for _ in range(14):
            y = int(rng.integers(0, H - 160)); x = int(rng.integers(0, W - 160))
            crop = img[y:y + 160, x:x + 160]
            _, bw = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
            cs, _h = cv2.findContours(bw, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            real += [c.reshape(-1, 2) for c in cs if len(c) >= 5]
        # random opened blobs
        for _ in range(10):
            m = np.zeros((90, 90), np.uint8)
            for _k in range(int(rng.integers(1, 4))):
                cv2.ellipse(m, (int(rng.integers(25, 65)), int(rng.integers(25, 65))),
                            (int(rng.integers(4, 22)), int(rng.integers(3, 16))), float(rng.uniform(0, 180)), 0, 360, 255, -1)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            cs, _h = cv2.findContours(m, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            real += [c.reshape(-1, 2) for c in cs if len(c) >= 5]
        order = rng.permutation(len(real))
        small = [real[i] for i in order if len(real[i]) < 25][:90]
        large = [real[i] for i in order if len(real[i]) >= 25][:45]
        for c in small:
            add("real_small", c)
        for c in large:
            add("real_large", c)
        for c in (small[:6] + large[:4]):
            add("real_first5", c[:5])

        # (c) degenerate
        for n in (6, 9, 12, 30):
            for kind, f in (("line_h", lambda i: (10 + 3 * i, 20)), ("line_v", lambda i: (20, 5 + 2 * i)),
                            ("line_d", lambda i: (4 + i, 4 + i)), ("line_d2", lambda i: (4 + 2 * i, 40 - 3 * i))):
                add(kind, [f(i) for i in range(n)])
        for kind in ("five_h", "five_v", "five_d"):
            add(kind, [(3 + i, 7) if kind == "five_h" else (7, 3 + i) if kind == "five_v" else (3 + i, 3 + i) for i in range(5)])
        for n in (5, 6, 10):
            add("same", [(7, 9)] * n)
        add("repeat2", [(1, 1), (1, 1), (5, 9), (5, 9), (3, 4), (3, 4), (3, 4)])
        add("repeat5", [(1, 1), (1, 1), (5, 9), (5, 9), (3, 4)])
        for n in (6, 8, 20):
            base = [(10 + 4 * i, 20) for i in range(n)]
            base[n // 2] = (base[n // 2][0], 21)
            add("near_collinear", base)
            add("near_collinear_big", [(5 * i, 100 + (1 if i == 3 else 0)) for i in range(n)])
        for _ in range(6):
            add("few_distinct", np.repeat(rng.integers(0, 30, size=(3, 2)), 3, axis=0))

        cv2.setRNGSeed(0)
        out = []
        for kind, pts in cases:
            try:
                ((cx, cy), (w, h), a) = cv2.fitEllipse(pts.reshape(-1, 1, 2))
                out.append({"kind": kind, "res": [cx, cy, w, h, a]})
            except cv2.error as e:
                cv2.setRNGSeed(0)
                out.append({"kind": kind, "error": True})
        lens = [len(p) for _k, p in cases]
        allpts = np.concatenate([p.ravel() for _k, p in cases]).astype(np.int32)

        # ellipse2Poly
        polys = []
        prng = np.random.default_rng(7)
        args = []
        for _ in range(40):
            args.append([int(prng.integers(-20, 80)), int(prng.integers(-20, 80)), int(prng.integers(0, 40)), int(prng.integers(0, 40)),
                         int(prng.integers(-720, 721))])
        args += [[14, 15, 6, 18, 133], [20, 20, 8, 3, -60], [10, 10, 0, 0, 0], [10, 10, 0, 5, 90], [10, 10, 7, 7, 360], [5, 5, 3, 9, 361],
                 [0, 0, 1, 1, 0], [3, 3, 1, 0, 45]]
        for a in args:
            p = cv2.ellipse2Poly((a[0], a[1]), (a[2], a[3]), a[4], 0, 360, 1)
            polys.append({"args": a, "pts": p.astype(np.int32).ravel().tolist()})
        # a few arcs / deltas
        for a in ([30, 30, 10, 20, 17, 30, 200, 5], [30, 30, 10, 20, -17, -50, 90, 7], [30, 30, 10, 20, 17, 300, 100, 30]):
            p = cv2.ellipse2Poly((a[0], a[1]), (a[2], a[3]), a[4], a[5], a[6], a[7])
            polys.append({"args": a[:5], "arc": a[5:], "pts": p.astype(np.int32).ravel().tolist()})

        res = np.array([c.get("res", [0] * 5) for c in out], dtype=np.float32)
        kinds = [c["kind"] for c in out]
        errs = [i for i, c in enumerate(out) if c.get("error")]
        polylens = [len(p["pts"]) for p in polys]
        polyall = np.array([v for p in polys for v in p["pts"]], dtype=np.int32)
        doc = {"kinds": kinds, "errors": errs, "res": _arr(res), "lens": lens, "points": _arr(allpts),
               "polyArgs": [p["args"] + p.get("arc", [0, 360, 1]) for p in polys], "polyLens": polylens, "polyPts": _arr(polyall)}
        pathlib.Path(fix_dir).mkdir(parents=True, exist_ok=True)
        (pathlib.Path(fix_dir) / "ellipse.json").write_text(json.dumps(doc), encoding="utf8")
    gen(Path(fix_dir), Path(image_path))  # noqa: F821


def _fixture_lapack(fix_dir: Path, image_path: Path) -> None:
    """fixturegen/lapack.py"""
    """Fixture generator for cv/lapack.ts: cv2.SVDecomp / SVBackSubst / solve(DECOMP_SVD) with m >= 25 rows
    (OpenCV's LAPACK HAL path). Inputs are generated by a tiny LCG so the TS test rebuilds them exactly."""
    import hashlib, json, pathlib, sys
    import cv2
    import numpy as np


    def lcg_matrix(m, n, seed, scale, mode):
        s = seed
        a = np.empty((m, n), dtype=np.float64)
        for i in range(m):
            for j in range(n):
                s = (s * 1103515245 + 12345) % 2147483648
                a[i, j] = (s / 2147483648.0 - 0.5) * scale
        if mode == "rank":  # duplicate / zero columns -> exactly rank deficient
            a[:, 3] = a[:, 0] * 2
            a[:, 4] = 0
        if mode == "line":  # collinear design matrix of a straight contour (fitEllipse degenerate input)
            for i in range(m):
                a[i, :] = [i * i, 0, 0, i, 0][:n] if n == 5 else [i * i, 0, 0][:n]
        return a


    def gen(fix_dir: pathlib.Path, image_path: pathlib.Path) -> None:
        cases = [(25, 5, 1, 1.0, "rand"), (26, 5, 2, 50.0, "rand"), (40, 5, 3, 1e-3, "rand"), (64, 5, 4, 1e4, "rand"),
                 (100, 5, 5, 1.0, "rand"), (300, 5, 6, 1.0, "rand"), (600, 5, 7, 20.0, "rand"), (30, 5, 8, 1.0, "rank"),
                 (45, 5, 9, 1.0, "line"), (25, 3, 10, 1.0, "rand"), (77, 3, 11, 5.0, "rand"), (250, 3, 12, 1.0, "rand"),
                 (33, 3, 13, 1.0, "line")]
        out = []
        for m, n, seed, scale, mode in cases:
            a = lcg_matrix(m, n, seed, scale, mode)
            if n == 5:
                w, u, vt = cv2.SVDecomp(a)
                x = cv2.SVBackSubst(w, u, vt, np.full((m, 1), 10000.0))
                out.append({"m": m, "n": n, "seed": seed, "scale": scale, "mode": mode, "w": w.ravel().tolist(),
                            "vt": vt.ravel().tolist(), "x": x.ravel().tolist(),
                            "uSha": hashlib.sha256(np.ascontiguousarray(u).tobytes()).hexdigest()})
            else:
                ok, x = cv2.solve(a, np.ones((m, 1)), flags=cv2.DECOMP_SVD)
                out.append({"m": m, "n": n, "seed": seed, "scale": scale, "mode": mode, "x": x.ravel().tolist()})
        pathlib.Path(fix_dir).mkdir(parents=True, exist_ok=True)
        (pathlib.Path(fix_dir) / "lapack.json").write_text(json.dumps(out), encoding="utf8")
    gen(Path(fix_dir), Path(image_path))  # noqa: F821


def _fixture_np_morph(fix_dir: Path, image_path: Path) -> None:
    """fixturegen/np_morph.py"""
    """Fixture generator for W4: np.json, morph.json, findpeaks.json (numpy 2.5.2 / cv2 5.0.0 / homr.find_peaks).

    Run: python np_morph.py <fix_dir> <image.png> [staff_mask_dir]
      staff_mask_dir: a directory holding staff_strong.u8 + meta.json (dump_homr_pre.py output). If absent,
      dump_homr_pre.py is run on <image.png> (slow, ~1 min).

    Compact encoding: big inputs are NOT stored; they are regenerated in the TS specs from a documented xorshift32
    stream (see xs32 below) and only their expected results / crc32 are stored.
    """
    import base64, json, pathlib, subprocess, sys, tempfile, zlib
    import numpy as np
    import cv2

    SCALES = [1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3]


    def xs32(seed, n):
        """xorshift32 stream: state ^= state<<13; state ^= state>>17; state ^= state<<5 (all mod 2^32)."""
        s = seed & 0xFFFFFFFF
        out = []
        for _ in range(n):
            s ^= (s << 13) & 0xFFFFFFFF
            s ^= s >> 17
            s ^= (s << 5) & 0xFFFFFFFF
            out.append(s)
        return out


    def gen_floats(n, seed):
        """mixed-magnitude floats: v = (h/2^32 - 0.37) * SCALES[(h>>>8) % 7]"""
        return [((h / 4294967296.0) - 0.37) * SCALES[(h >> 8) % 7] for h in xs32(seed, n)]


    def gen_ints(n, seed, mod):
        return [h % mod for h in xs32(seed, n)]


    def crc(a):
        return zlib.crc32(np.ascontiguousarray(a).tobytes()) & 0xFFFFFFFF


    def enc(x):
        """json-safe float (NaN/inf as strings)"""
        x = float(x)
        if x != x:
            return "NaN"
        if x == float("inf"):
            return "Infinity"
        if x == float("-inf"):
            return "-Infinity"
        return x


    def arr(a):
        a = np.ascontiguousarray(a)
        return {"shape": list(a.shape), "dtype": str(a.dtype),
                "zb64": base64.b64encode(zlib.compress(a.tobytes(), 9)).decode()}


    def gen_np():
        out = {}
        # sums/means/stds of float lists
        lens = list(range(0, 41)) + [63, 64, 65, 127, 128, 129, 130, 135, 136, 137, 255, 256, 257, 300, 511, 512, 513,
                                     1000, 1023, 1024, 2047, 2048, 3001, 5000]
        fl = []
        for i, n in enumerate(lens):
            seed = 1000 + i
            a = np.array(gen_floats(n, seed), dtype=np.float64)
            with np.errstate(all="ignore"):
                import warnings
                warnings.simplefilter("ignore")
                fl.append([n, seed, enc(np.sum(a)), enc(np.mean(a)), enc(np.std(a)), enc(np.median(a))])
        out["floatStats"] = fl  # [n, seed, sum, mean, std, median]
        # integer (uint16 histogram) arrays
        il = []
        for i, n in enumerate([1, 2, 3, 7, 8, 9, 100, 127, 129, 500, 1000, 1921, 2326, 3000]):
            seed = 5000 + i
            mod = [3, 40, 2000][i % 3]
            a = np.array(gen_ints(n, seed, mod), dtype=np.uint16)
            il.append([n, seed, mod, enc(np.mean(a)), enc(np.std(a)), enc(np.median(a))])
        out["uint16Stats"] = il
        # explicit edge cases
        edge = [[], [0.5], [-0.0], [-0.0, -0.0], [0.0, -0.0], [1e308, 1e308], [1.0, 2.0], [3.0, 1.0, 2.0, 4.0],
                [float("nan"), 1.0], [float("inf"), 1.0], [0.1] * 9, [0.1] * 200, [1.5, -1.5, 1e-17, 1.0, 1.0]]
        ev = []
        import warnings
        warnings.simplefilter("ignore")
        for e in edge:
            a = np.array(e, dtype=np.float64)
            ev.append({"a": [enc(v) for v in e], "sum": enc(np.sum(a)), "mean": enc(np.mean(a)), "std": enc(np.std(a)),
                       "median": enc(np.median(a))})
        out["edge"] = ev
        # argsort: tie-heavy arrays; value = h % nv (float64). entry [n, seed, nv, crc32(int64 result)]
        asr = []
        cnt = 0
        def add(n, seed, nv):
            a = np.array(gen_ints(n, seed, nv), dtype=np.float64)
            r = np.argsort(a)
            asr.append([n, seed, nv, crc(r.astype(np.int64))])
        nvs = [2, 3, 4, 7, 40]
        for n in range(1, 301):
            add(n, 9000 + n, nvs[n % 5])
        for n in (257, 300, 400, 513, 700, 1000, 2000, 3000):
            for nv in (2, 3, 5, 100000):
                add(n, 7000 + n + nv, nv)
        out["argsort"] = asr  # random continuous when nv = 100000 (values h % nv still has ties; fine)
        # argsort of 0.5-quantised normal-ish values (homr-like peak heights): value = (h%97)/2
        asr2 = []
        for n in list(range(1, 41)) + [64, 100, 129, 200, 255, 256, 257, 258, 500]:
            seed = 4000 + n
            a = np.array([(h % 97) / 2.0 for h in xs32(seed, n)], dtype=np.float64)
            asr2.append([n, seed, crc(np.argsort(a).astype(np.int64))])
        out["argsortHalf"] = asr2
        # pyFloorDiv / pyRound
        fd = []
        for a, b in [(7.0, 2.0), (-7.0, 2.0), (7.0, -2.0), (-7.0, -2.0), (0.0, 3.0), (-0.0, 3.0), (0.0, -3.0), (-0.0, -3.0),
                     (1.0, 0.1), (0.3, 0.1), (5.5, 1.1), (1e300, 3.0), (-1e-300, 5.0), (1e-300, -5.0), (2.5, 0.5),
                     (float("inf"), 2.0), (float("nan"), 2.0), (6.0, float("inf")), (-6.0, float("inf")), (17.3, 2.4)]:
            fd.append([enc(a), enc(b), enc(a // b)])
        rng = np.random.default_rng(3)
        for _ in range(50):
            a = float(rng.normal() * 10.0 ** rng.integers(-3, 6))
            b = float(rng.normal() * 10.0 ** rng.integers(-3, 3))
            if b != 0:
                fd.append([enc(a), enc(b), enc(a // b)])
        out["floorDiv"] = fd
        rd = []
        for x in [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.49999999999999994, -0.49999999999999994, 4503599627370497.5,
                  2.675, 1e15 + 0.5, 0.0, -0.0, 1e22, 123456.5, 0.5000000000000001, 3.4999999999999996, -3.5]:
            rd.append([enc(x), int(round(x)) if abs(x) < 1e22 else float(round(x))])
        for _ in range(60):
            x = float(rng.normal() * 10.0 ** rng.integers(0, 4))
            if rng.random() < 0.4:
                x = float(np.round(x * 2) / 2)
            rd.append([enc(x), int(round(x))])
        out["round"] = rd
        return out


    def kernel_bits(kw, kh):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh))


    def gen_morph(mask_u8):
        out = {}
        explicit = {}
        for kw, kh in [(1, 2), (1, 5), (5, 35), (5, 3), (9, 3), (1, 1), (2, 2), (3, 3), (1, 10), (10, 1), (4, 7), (7, 4)]:
            explicit[f"{kw}x{kh}"] = kernel_bits(kw, kh).flatten().tolist()
        out["ellipse"] = explicit
        rng = np.random.default_rng(11)
        rs = []
        for _ in range(150):
            kw, kh = int(rng.integers(1, 40)), int(rng.integers(1, 60))
            rs.append([kw, kh, crc(kernel_bits(kw, kh))])
        out["ellipseRandom"] = rs
        # dilate/erode on hash-generated images. [w, h, seed, mode, kw, kh, kind, crcDilate, crcErode]
        cases = []
        kinds = ["ellipse", "rect", "custom"]

        def custom(kw, kh, seed):
            hs = xs32(seed, kw * kh)
            return np.array([1 if v % 3 else 0 for v in hs], dtype=np.uint8).reshape(kh, kw)

        def gen_img(w, h, seed, mode):
            hs = xs32(seed, w * h)
            if mode == "gray":
                return np.array([v % 256 for v in hs], dtype=np.uint8).reshape(h, w)
            if mode == "sparse":  # ~3% ones
                return np.array([1 if v % 100 < 3 else 0 for v in hs], dtype=np.uint8).reshape(h, w)
            return np.array([1 if v % 100 >= 3 else 0 for v in hs], dtype=np.uint8).reshape(h, w)  # dense (erode-ish)

        for i in range(45):
            w, h = int(rng.integers(1, 60)), int(rng.integers(1, 60))
            seed = 20000 + i
            mode = ["gray", "sparse", "dense"][i % 3]
            kw, kh = int(rng.integers(1, 12)), int(rng.integers(1, 15))
            kind = kinds[i % 3]
            if kind == "ellipse":
                k = kernel_bits(kw, kh)
            elif kind == "rect":
                k = np.ones((kh, kw), np.uint8)
            else:
                k = custom(kw, kh, seed + 1)
            img = gen_img(w, h, seed, mode)
            cases.append([w, h, seed, mode, kw, kh, kind, crc(cv2.dilate(img, k)), crc(cv2.erode(img, k))])
        out["cases"] = cases
        # homr's own kernels on a larger hash image
        homr = []
        for (w, h, seed, mode) in [(97, 211, 31337, "sparse"), (300, 150, 4242, "dense")]:
            img = gen_img(w, h, seed, mode)
            row = [w, h, seed, mode]
            for kw, kh in [(5, 35), (1, 5), (5, 3), (9, 3)]:
                k = kernel_bits(kw, kh)
                row += [crc(cv2.dilate(img, k)), crc(cv2.erode(img, k))]
            homr.append(row)
        out["homr"] = homr
        # real staff-mask crop (0/1), stored raw
        crop = np.ascontiguousarray(mask_u8[300:500, 200:360])
        k535 = kernel_bits(5, 35)
        out["real"] = {"img": arr(crop),
                       "d535": crc(cv2.dilate(crop, k535)), "e15": crc(cv2.erode(crop, kernel_bits(1, 5))),
                       "e53": crc(cv2.erode(crop, kernel_bits(5, 3))), "d93": crc(cv2.dilate(crop, kernel_bits(9, 3))),
                       "pipeline": crc(cv2.dilate(cv2.erode(crop, kernel_bits(1, 5)), k535))}
        # subtract (saturating)
        a = np.array([v % 256 for v in xs32(77, 500)], dtype=np.uint8)
        b = np.array([v % 256 for v in xs32(78, 500)], dtype=np.uint8)
        out["subtract"] = {"n": 500, "seedA": 77, "seedB": 78, "crc": crc(cv2.subtract(a, b))}
        return out


    def gen_findpeaks(mask_u8):
        from homr import find_peaks
        out = {}
        # synthetic signals: value = (h % lv) / 2, normalised like homr -> (x-mean)/std
        syn = []
        rng = np.random.default_rng(5)
        for i in range(80):
            n = int(rng.integers(3, 260)) if i > 3 else [0, 1, 2, 3][i]
            seed = 60000 + i
            lv = int(rng.integers(2, 9))
            x = np.array([(h % lv) / 2.0 for h in xs32(seed, n)], dtype=np.float64)
            if i % 2 == 0 and n > 0:
                x = (x - np.mean(x)) / np.std(x) if np.std(x) > 0 else x
            height = [None, 0.0, 0.5, 1.0][int(rng.integers(0, 4))]
            distance = [None, 2.0, 5.0, 9.5, 20.0][int(rng.integers(0, 5))]
            prom = [None, 1.0, 0.5][int(rng.integers(0, 3))]
            p, _ = find_peaks.find_peaks(x, height=height, distance=distance, prominence=prom)
            syn.append([n, seed, lv, i % 2 == 0, height, distance, prom, [int(v) for v in p]])
        out["synthetic"] = syn  # [n, seed, levels, normalised, height, distance, prominence, peaks]
        # real: row counts of vertical slices of a staff mask, as homr's find_horizontal_lines computes them
        real = []
        H, W = mask_u8.shape
        for x0, x1, unit in [(120, 180, 18.0), (400, 460, 18.0), (800, 830, 19.5), (1200, 1290, 17.2),
                             (1500, 1560, 21.0), (1700, 1730, 20.0)]:
            image = mask_u8[:, x0:x1]
            count = np.zeros(len(image), dtype=np.uint16)
            sub_ys, _ = np.where(image > 0)
            for y in sub_ys:
                count[y] += 1
            count = np.insert(count, [0, len(count)], [0, 0])
            mean = np.mean(count)
            std = np.std(count)
            norm = (count - mean) / std
            entry = {"counts": arr(count.astype(np.int32)), "mean": enc(mean), "std": enc(std), "normCrc": crc(norm),
                     "runs": []}
            for thr in (0.0, 0.5, 1.5):
                p, _ = find_peaks.find_peaks(norm, height=thr, distance=unit, prominence=1)
                entry["runs"].append([thr, unit, [int(v) for v in p]])
            real.append(entry)
        out["real"] = real
        return out


    def load_mask(image_path, mask_dir):
        if mask_dir is None:
            mask_dir = pathlib.Path(tempfile.mkdtemp())
            dump = pathlib.Path(_THIS_DIR) / "dump_homr_pre.py"
            subprocess.check_call([sys.executable, str(dump), str(image_path), str(mask_dir)])
            mask_dir = next(p for p in mask_dir.iterdir() if p.is_dir())
        mask_dir = pathlib.Path(mask_dir)
        meta = json.loads((mask_dir / "meta.json").read_text())
        shape = meta["arrays"]["staff_strong"]["shape"]
        return np.fromfile(mask_dir / "staff_strong.u8", dtype=np.uint8).reshape(shape)


    def gen(fix_dir, image_path, mask_dir=None):
        fix_dir = pathlib.Path(fix_dir)
        fix_dir.mkdir(parents=True, exist_ok=True)
        mask = load_mask(image_path, mask_dir)
        for name, obj in (("np.json", gen_np()), ("morph.json", gen_morph(mask)), ("findpeaks.json", gen_findpeaks(mask))):
            (fix_dir / name).write_text(json.dumps(obj, separators=(",", ":")))
            print(name, (fix_dir / name).stat().st_size)
    gen(Path(fix_dir), Path(image_path))  # noqa: F821


def _fixture_model(fix_dir: Path, image_path: Path) -> None:
    """fixturegen/model.py"""
    """Fixture generator for tests/homr-detect-model.spec.ts (real homr classes).

    Usage: python model.py <fix_dir> <image>   (image unused)
    """
    import json
    import pathlib
    import sys
    from types import SimpleNamespace

    import cv2
    import numpy as np

    from homr import bounding_boxes as bb
    from homr import constants
    from homr.model import (
        BarLine,
        Clef,
        MultiStaff,
        Note,
        Rest,
        Staff,
        StaffPoint,
    )
    from homr.bounding_boxes import BoundingBox, BoundingEllipse, RotatedBoundingBox


    def tr(p):
        return (1.1 * p[0] + 0.01 * p[1] + 3.0, 0.02 * p[0] + 0.9 * p[1] - 2.0)


    def sp_json(p):
        return {"x": float(p.x), "y": [float(v) for v in p.y], "angle": float(p.angle),
                "avg": float(p.average_unit_size)}


    def staff_json(s):
        return {
            "grid": [sp_json(p) for p in s.grid],
            "minX": float(s.min_x), "maxX": float(s.max_x),
            "minY": float(s.min_y), "maxY": float(s.max_y),
            "avg": float(s.average_unit_size), "yTol": float(s._y_tolerance),
            "isGrand": s.is_grandstaff, "nsym": len(s.symbols),
        }


    def ident(lst, x):
        return next(i for i, y in enumerate(lst) if y is x)


    def attempt(f):
        try:
            return f()
        except Exception as e:  # noqa: BLE001
            return {"error": type(e).__name__ + ": " + str(e)}


    def make_points(rng, xs, nlines=5, u=11.0):
        pts = []
        y0 = round(float(rng.uniform(20, 60)), 2)
        for x in xs:
            spacing = np.abs(u + rng.normal(0, 0.7, size=nlines - 1))
            y = [round(y0 + float(rng.uniform(-1, 1)), 2)]
            for sgap in spacing:
                y.append(round(y[-1] + float(sgap), 2))
            pts.append(StaffPoint(float(x), y, round(float(rng.normal(0, 0.5)), 2)))
        return pts


    def grid_in(g):
        return [{"x": float(p.x), "y": [float(v) for v in p.y], "angle": float(p.angle)} for p in g]


    def gen(fix_dir: pathlib.Path, image_path: pathlib.Path) -> None:
        rng = np.random.default_rng(20240607)
        out = {}

        # ---- constants
        units = [0.0, 1.0, 1.25, 1.75, 2.5, 3.3333333333333335, 7.1, 11.0, 12.5, 0.3]
        fns = ["tolerance_for_staff_line_detection", "max_line_gap_size", "is_short_line",
               "is_short_connected_line", "min_height_for_brace_rough", "max_width_for_brace_rough",
               "min_height_for_brace", "tolerance_for_touching_clefs", "tolerance_for_staff_at_any_point",
               "tolerance_note_grouping", "bar_line_max_width", "bar_line_min_height",
               "black_spot_removal_threshold"]
        out["constants"] = {
            "units": units,
            "fns": {n: [getattr(constants, n)(u) for u in units] for n in fns},
            "vars": {n: getattr(constants, n) for n in [
                "number_of_lines_on_a_staff", "max_number_of_ledger_lines", "staff_line_segment_x_tolerance",
                "minimum_connections_to_form_combined_staff", "duration_of_quarter", "image_noise_limit",
                "staff_position_tolerance", "max_angle_for_lines_to_be_parallel", "NOTEHEAD_SIZE_RATIO"]},
        }

        # ---- staff points
        sps = []
        for k in range(4):
            nl = 5 if k < 3 else 10
            p = make_points(rng, [float(rng.uniform(0, 100))], nl)[0]
            queries = []
            for _ in range(5):
                cy = round(float(rng.uniform(p.y[0] - 3 * p.average_unit_size, p.y[-1] + 3 * p.average_unit_size)), 1)
                queries.append({"c": [1.0, cy], "pos": p.find_position_in_unit_sizes(SimpleNamespace(center=(1.0, cy)))})
            t = p.transform_coordinates(tr)
            sps.append({"p": grid_in([p])[0], "avg": float(p.average_unit_size), "q": queries, "t": sp_json(t)})
        # exact ties / half-even cases on integer lines
        pint = StaffPoint(5.0, [10.0, 20.0, 30.0, 40.0, 50.0], 0.0)
        tie = []
        for cy in [15.0, 25.0, 12.5, 17.5, 22.5, 7.5, 0.0, 55.0, 62.5, 70.0, 45.0, 35.0]:
            tie.append({"c": [1.0, cy], "pos": pint.find_position_in_unit_sizes(SimpleNamespace(center=(1.0, cy)))})
        out["staffPoints"] = {"cases": sps, "tie": tie, "tieP": grid_in([pint])[0]}

        # merge of staff points
        a = make_points(rng, [3.0])[0]
        b = StaffPoint(3.0, [v + 100 for v in a.y], 1.5)
        c = StaffPoint(3.0005, [v + 100 for v in a.y], 1.5)
        d = StaffPoint(3.01, [v + 100 for v in a.y], 1.5)
        out["spMerge"] = [
            {"a": grid_in([a])[0], "b": grid_in([b])[0], "res": attempt(lambda: sp_json(a.merge(b)))},
            {"a": grid_in([a])[0], "b": grid_in([c])[0], "res": attempt(lambda: sp_json(a.merge(c)))},
            {"a": grid_in([a])[0], "b": grid_in([d])[0], "res": attempt(lambda: sp_json(a.merge(d)))},
        ]
        out["spBad"] = {"n": 4, "err": attempt(lambda: StaffPoint(0.0, [1.0, 2.0, 3.0, 4.0], 0.0))}

        # ---- staffs
        staffs = []
        for k in range(2):
            xs = [round(float(x), 1) for x in np.sort(rng.uniform(0, 300, size=5))]
            grid = make_points(rng, xs)
            s = Staff(grid)
            qs = []
            for _ in range(7):
                qx = round(float(rng.uniform(-80, 380)), 1)
                qy = round(float(rng.uniform(s.min_y - 80, s.max_y + 80)), 1)
                gp = s.get_at(qx)
                qs.append({"x": qx, "y": qy, "at": None if gp is None else grid.index(gp),
                           "zone": s.is_on_staff_zone(SimpleNamespace(center=(qx, qy))),
                           "yd": s.y_distance_to((qx, qy))})
            staffs.append({"grid": grid_in(grid), "s": staff_json(s), "q": qs})
        # get_at tie: x exactly between two points (first wins)
        tg = [StaffPoint(10.0, [0, 10, 20, 30, 40.0], 0.0), StaffPoint(20.0, [1, 11, 21, 31, 41.0], 0.0),
              StaffPoint(30.0, [2, 12, 22, 32, 42.0], 0.0)]
        ts = Staff(tg)
        ties = []
        for qx in [15.0, 25.0, 5.0, 100.0, 80.0, 81.0, -40.0, -41.0]:
            gp = ts.get_at(qx)
            ties.append({"x": qx, "at": None if gp is None else tg.index(gp)})
        out["staffs"] = {"cases": staffs, "tieGrid": grid_in(tg), "tie": ties}

        # extend_to_x_range
        base = Staff(make_points(rng, [10.0, 20.0, 30.0]))
        ext = []
        for mn, mx in [(0, 40), (-1, -1), (5, 50)]:
            e = base.extend_to_x_range(mn, mx)
            ext.append({"min": mn, "max": mx, "s": staff_json(e)})
        out["extend"] = {"grid": grid_in(base.grid), "cases": ext}

        # merge staffs (rounding half-even + overwrite), incl. error case
        def mk(xs, off):
            return Staff([StaffPoint(float(x), [off + 10.0 * i + 0.25 * j for i in range(5)], 0.1 * j)
                          for j, x in enumerate(xs)])
        merges = []
        pairs = [
            ([0.5, 1.5, 2.5, 3.5], [0.5, 1.5, 2.5, 3.5], 0.0, 100.0),
            ([0.5, 1.5, 2.5, 3.5], [0.5, 1.5, 2.5, 3.5, 4.5], 0.0, 100.0),
            ([0.0, 10.0, 20.0, 30.0], [10.0, 20.0, 40.0], 0.0, 100.0),
            ([0.0, 10.0, 20.0], [1.0, 11.0], 0.0, 100.0),
            ([-0.5, 0.5, 1.5], [-0.5, 0.5, 1.5], 0.0, 100.0),
        ]
        for xa, xb, oa, ob in pairs:
            A, B = mk(xa, oa), mk(xb, ob)
            merges.append({"xa": xa, "xb": xb, "oa": oa, "ob": ob,
                           "res": attempt(lambda: staff_json(A.merge(B)))})
        out["staffMerge"] = merges

        # staff transform + symbols
        gx = [10.0, 20.0, 30.0]
        sgrid = make_points(rng, gx)
        S = Staff(sgrid)
        ell = BoundingEllipse(((50.0, 40.0), (14.0, 10.0), 20.0), np.zeros((0, 1, 2), np.int32), 3)
        stem = RotatedBoundingBox(((50.0, 40.0), (2.0, 30.0), 90.0), np.zeros((0, 1, 2), np.int32), 4)
        note = Note(ell, 3, stem, None)
        note.has_dot = True
        note.beams.append(stem)
        bar = BarLine(stem)
        clef = Clef(BoundingBox([10, 20, 30, 60], np.zeros((0, 1, 2), np.int32), 5))
        rest = Rest(BoundingBox([100, 20, 110, 30], np.zeros((0, 1, 2), np.int32), 6))
        for sy in (note, bar, clef, rest):
            S.add_symbol(sy)
        S.is_grandstaff = True
        T = S.transform_coordinates(tr)
        out["staffTransform"] = {
            "grid": grid_in(sgrid),
            "ell": {"box": [list(ell.box[0]), list(ell.box[1]), ell.box[2]]},
            "stem": {"box": [list(stem.box[0]), list(stem.box[1]), stem.box[2]]},
            "bbox": [10, 20, 30, 60], "rbox": [100, 20, 110, 30],
            "out": {
                "s": staff_json(T),
                "symbols": [{"type": type(x).__name__, "center": [float(v) for v in x.center],
                             "hasDot": bool(getattr(x, "has_dot", False)),
                             "nbeams": len(getattr(x, "beams", []))} for x in T.symbols],
                "notes": len(S.get_notes()), "bars": len(S.get_bar_lines()), "clefs": len(S.get_clefs()),
                "nNotes": S.get_number_of_notes(), "exceptNotes": len(S.get_all_except_notes()),
                "copy": staff_json(S.copy()),
            },
            "nonIdentCopy": {"center": [float(v) for v in note.copy().center], "hasDot": note.copy().has_dot},
        }

        # ---- MultiStaff
        def ms_staff(miny, id_):
            return Staff([StaffPoint(float(x), [miny + 10.0 * i for i in range(5)], 0.0) for x in (0.0, 10.0, 20.0)])

        def rb(cx, cy, w, h, ang, i):
            return RotatedBoundingBox(((cx, cy), (w, h), ang), np.zeros((0, 1, 2), np.int32), i)

        # staff min_y values with duplicates (stable sort)
        miny = [50.0, 10.0, 50.0, 30.0, 10.0]
        st = [ms_staff(m, i) for i, m in enumerate(miny)]
        conns = [rb(5, 5, 2, 20, 0.0, 0), rb(5.0, 5.0, 2.0, 20.0, -0.0, 1), rb(6, 5, 2, 20, 0.0, 2),
                 rb(5, 5, 20, 2, 90.0, 3)]  # [1] == [0]; [3] normalised -> (5,5),(2,20),0 == [0]
        results = {}
        m = MultiStaff(st, [conns[0], conns[2]])
        results["order"] = [st.index(s) for s in m.staffs]
        m2 = MultiStaff([st[0], st[2]], [conns[1], conns[2]])
        mm = m.merge(m2)
        results["mergeStaffs"] = [st.index(s) for s in mm.staffs]
        results["mergeConns"] = [ident(conns, c) for c in mm.connections]
        mm2 = MultiStaff([st[3]], [conns[3], conns[0]]).merge(MultiStaff([st[3]], [conns[1], conns[2]]))
        results["merge2Staffs"] = [st.index(s) for s in mm2.staffs]
        results["merge2Conns"] = [ident(conns, c) for c in mm2.connections]
        results["boxEq"] = [[bool(conns[i] == conns[j]) for j in range(4)] for i in range(4)]
        results["boxEqBox"] = [list(map(lambda v: v, conns[i].box[0])) + list(conns[i].box[1]) + [conns[i].box[2]]
                               for i in range(4)]
        ga = []
        for n in range(0, 6):
            sts = [ms_staff(10.0 + 70 * i, i) for i in range(n)]
            g = MultiStaff(sts, [conns[0]]).create_grandstaffs()
            entry = []
            for s in g.staffs:
                if s in sts:
                    entry.append({"src": sts.index(s)})
                else:
                    entry.append({"merged": staff_json(s)})
            bp = MultiStaff(sts, [conns[0]]).break_apart()
            ga.append({"n": n, "res": entry, "conns": len(g.connections),
                       "same": g is not None, "break": [[sts.index(s) for s in b.staffs] + [len(b.connections)] for b in bp]})
        results["grand"] = ga
        out["multi"] = {"miny": miny, "conns": [{"c": [5, 5], "box": [[c.box[0][0], c.box[0][1]],
                                                                      [c.size[0], c.size[1]], c.box[2]]}
                                                 for c in conns], "res": results}

        # ---- AngledBoundingBox normalisation
        angles = [0.0, 45.0, 45.0001, -45.0, -45.0001, 90.0, -90.0, 135.0, 135.0001, -135.0, -135.0001,
                  180.0, -180.0, 179.5, -179.5, 60.0, -60.0, 100.0, -100.0, 10.0, -10.0, -0.0]
        angles += [round(float(a), 1) for a in rng.uniform(-181, 181, size=4)]
        abox = []
        for a in angles:
            box = ((round(float(rng.uniform(5, 50)), 1), round(float(rng.uniform(5, 50)), 1)),
                   (round(float(rng.uniform(1, 30)), 1), round(float(rng.uniform(1, 30)), 1)), a)
            r = RotatedBoundingBox(box, np.zeros((0, 1, 2), np.int32), 7)
            abox.append({"in": [list(box[0]), list(box[1]), box[2]],
                         "box": [list(r.box[0]), list(r.box[1]), r.box[2]],
                         "tl": [float(v) for v in r.top_left], "bl": [float(v) for v in r.bottom_left],
                         "tr": [float(v) for v in r.top_right], "br": [float(v) for v in r.bottom_right],
                         "tbb": list(r.to_bounding_box().box),
                         "extrap": float(r.get_center_extrapolated(13.5)),
                         "thick": [[float(v) for v in r.make_box_thicker(3).box[0]],
                                   [float(v) for v in r.make_box_thicker(3).box[1]], r.make_box_thicker(3).box[2]],
                         "tallkeep": [[float(v) for v in r.make_box_taller_keep_center(5).box[0]],
                                      [float(v) for v in r.make_box_taller_keep_center(5).box[1]]],
                         "emd": [float(v) for v in r.ensure_min_dimension(20, 20).box[1]],
                         "move": [float(v) for v in r.move_to_x_horizontal_by(7).box[0]]})
        out["angled"] = abox

        # is_overlapping_extrapolated with fake polygons (pure arithmetic)
        ext_cases = []
        for _ in range(24):
            u = round(float(rng.uniform(5, 15)), 1)
            bx1 = ((round(float(rng.uniform(0, 200)), 1), round(float(rng.uniform(0, 30)), 1)),
                   (round(float(rng.uniform(5, 120)), 1), round(float(rng.uniform(1, 4)), 1)), round(float(rng.uniform(-3, 3)), 1))
            bx2 = ((round(float(rng.uniform(0, 200)), 1), round(float(rng.uniform(0, 30)), 1)),
                   (round(float(rng.uniform(5, 120)), 1), round(float(rng.uniform(1, 4)), 1)), round(float(rng.uniform(-3, 3)), 1))
            r1 = RotatedBoundingBox(bx1, np.zeros((0, 1, 2), np.int32))
            r2 = RotatedBoundingBox(bx2, np.zeros((0, 1, 2), np.int32))
            ext_cases.append({"a": [list(bx1[0]), list(bx1[1]), bx1[2]], "b": [list(bx2[0]), list(bx2[1]), bx2[2]],
                              "u": u, "res": bool(r1.is_overlapping_extrapolated(r2, u)),
                              "res2": bool(r2.is_overlapping_extrapolated(r1, u))})
        out["extrapolated"] = ext_cases

        # ---- grouping with fake overlap predicate
        group_cases = []
        for n, p in [(1, 0.5), (2, 0.5), (6, 0.2), (9, 0.15), (12, 0.12), (12, 0.25), (15, 0.1)]:
            for _rep in range(2):
                edges = set()
                for i in range(n):
                    for j in range(i + 1, n):
                        if rng.random() < p:
                            edges.add((i, j))
                boxes = [rb(float(i), 0.0, 1.0, 1.0, 0.0, i) for i in range(n)]

                def fake(g1, g2, edges=edges):
                    for x in g1:
                        for y in g2:
                            if (x.debug_id, y.debug_id) in edges or (y.debug_id, x.debug_id) in edges:
                                return True
                    return False
                orig = bb._do_groups_overlap
                bb._do_groups_overlap = fake
                try:
                    opt = bb.merge_overlaying_bounding_boxes(boxes)
                    rec = bb._merge_groups_recursive([[b] for b in boxes], 0)
                finally:
                    bb._do_groups_overlap = orig
                group_cases.append({"n": n, "edges": sorted(list(e) for e in edges),
                                    "opt": [[b.debug_id for b in g] for g in opt],
                                    "rec": [[b.debug_id for b in g] for g in rec]})
        out["groups"] = group_cases

        # ---- union find
        uf_ops = []
        n = 10
        uf = bb.UnionFind(n)
        ops = []
        for _ in range(14):
            i, j = int(rng.integers(0, n)), int(rng.integers(0, n))
            uf.union(i, j)
            ops.append([i, j])
        out["unionFind"] = {"n": n, "ops": ops, "find": [uf.find(i) for i in range(n)],
                            "parent": list(uf.parent), "rank": list(uf.rank)}

        # ---- staff regions
        from homr.staff_regions import StaffRegions
        sregs = [ms_staff(m, 0) for m in (10.0, 100.0, 200.0)]
        reg = StaffRegions([MultiStaff([sregs[0]], []), MultiStaff([sregs[1], sregs[2]], [])])
        out["regions"] = {"miny": [10.0, 100.0, 200.0],
                          "centers": [list(c) for c in reg.centers],
                          "q": [{"y": y, "above": reg.get_start_of_closest_staff_above(y),
                                 "below": reg.get_start_of_closest_staff_below(y)}
                                for y in [-5.0, 10.0, 30.0, 50.0, 70.0, 99.0, 140.0, 240.0, 260.0, 1000.0]]}

        (fix_dir / "model.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    gen(Path(fix_dir), Path(image_path))  # noqa: F821


def _fixture_boxes(fix_dir: Path, image_path: Path) -> None:
    """fixturegen/boxes.py"""
    """Fixture generator for tests/homr-detect-boxes.spec.ts (real homr + cv2).

    Usage: python boxes.py <fix_dir> <image>
    Writes <fix_dir>/boxes.json.

    fitEllipse consumes cv::theRNG(); cv2.setRNGSeed(0) resets it to OpenCV's default state
    (RNG(0xffffffff)) before every create_bounding_ellipses call, which is what the TS test
    reproduces with a fresh CvRng().
    """
    import base64
    import json
    import pathlib
    import sys
    import zlib

    import cv2
    import numpy as np

    from homr import bounding_boxes as bb


    def enc(a):
        a = np.ascontiguousarray(a)
        return {"shape": list(a.shape), "dtype": str(a.dtype),
                "zb64": base64.b64encode(zlib.compress(a.tobytes(), 9)).decode("ascii")}


    def h32(arr):
        h = 0
        for v in np.asarray(arr).astype(np.int64).ravel().tolist():
            h = (h * 31 + (v & 0xFFFFFFFF)) & 0xFFFFFFFF
        return h


    def box_json(b, full_polygon):
        d = {"box": [[float(b.box[0][0]), float(b.box[0][1])], [float(b.box[1][0]), float(b.box[1][1])], float(b.box[2])],
             "id": int(b.debug_id), "nc": int(len(b.contours)), "hc": h32(b.contours)}
        if full_polygon:
            d["polygon"] = [int(v) for v in np.asarray(b.polygon).ravel()]
        else:
            d["np"] = int(len(np.asarray(b.polygon).reshape(-1, 2)))
            d["hp"] = h32(b.polygon)
        return d


    def bits(m):
        return "".join("1" if v else "0" for row in m for v in row)


    def gen(fix_dir: pathlib.Path, image_path: pathlib.Path) -> None:
        rng = np.random.default_rng(777)
        masks = []
        # random shapes: filled ellipses / rectangles / thin lines (some touching, some not)
        for k in range(5):
            h, w = int(rng.integers(36, 50)), int(rng.integers(44, 64))
            m = np.zeros((h, w), np.uint8)
            for _ in range(int(rng.integers(5, 9))):
                kind = int(rng.integers(0, 3))
                cx, cy = int(rng.integers(4, w - 4)), int(rng.integers(4, h - 4))
                if kind == 0:
                    cv2.ellipse(m, (cx, cy), (int(rng.integers(2, 7)), int(rng.integers(2, 5))),
                                float(rng.uniform(0, 180)), 0, 360, 255, -1)
                elif kind == 1:
                    cv2.rectangle(m, (cx, cy), (cx + int(rng.integers(2, 8)), cy + int(rng.integers(2, 8))), 255, -1)
                else:
                    cv2.line(m, (cx, cy), (int(rng.integers(0, w)), int(rng.integers(0, h))), 255, int(rng.integers(1, 3)))
            masks.append(m)
        # crops of a real page
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            bin_img = (img < 128).astype(np.uint8) * 255
            tries = 0
            while len(masks) < 6 and tries < 500:
                tries += 1
                y = int(rng.integers(0, bin_img.shape[0] - 48))
                x = int(rng.integers(0, bin_img.shape[1] - 64))
                crop = bin_img[y:y + 48, x:x + 64].copy()
                if 150 * 255 < int(crop.sum()) < 450 * 255:
                    masks.append(crop)

        out = {"cases": []}
        for m in masks:
            case = {"img": enc(m), "rot": [], "ell": []}
            variants = [
                {"skip_merging": True},
                {},
                {"min_size": (3, 3), "max_size": (30, 0)},
                {"thicken_boxes": 2},
            ]
            for v in variants:
                r = bb.create_rotated_bounding_boxes(m, **v)
                case["rot"].append({"opts": {"skipMerging": v.get("skip_merging", False),
                                             "minSize": v.get("min_size"), "maxSize": v.get("max_size"),
                                             "thickenBoxes": v.get("thicken_boxes")},
                                    "res": [box_json(b, True) for b in r]})
            evars = [
                {"skip_merging": True},
                {},
                {"min_size": (4, 4), "max_size": (40, 40)},
                {"skip_merging": True, "min_size": (3, 6), "max_size": (30, 30)},
            ]
            for v in evars:
                cv2.setRNGSeed(0)
                r = bb.create_bounding_ellipses(m, **v)
                case["ell"].append({"opts": {"skipMerging": v.get("skip_merging", False),
                                             "minSize": v.get("min_size"), "maxSize": v.get("max_size")},
                                    "res": [box_json(b, False) for b in r]})
            # pairwise predicates on the unmerged rotated boxes and ellipses
            rb = bb.create_rotated_bounding_boxes(m, skip_merging=True)[:5]
            cv2.setRNGSeed(0)
            eb = bb.create_bounding_ellipses(m, skip_merging=True)[:5]
            bbx = [b.to_bounding_box() for b in rb]
            case["pairs"] = {
                "nr": len(rb), "ne": len(eb),
                "rotOverlap": bits([[a.is_overlapping(b) for b in rb] for a in rb]),
                "rotIntersect": bits([[a.is_intersecting(b) for b in rb] for a in rb]),
                "rotExtrap": bits([[a.is_overlapping_extrapolated(b, 10.0) for b in rb] for a in rb]),
                "rotExtrap4": bits([[a.is_overlapping_extrapolated(b, 4.5) for b in rb] for a in rb]),
                "ellOverlap": bits([[a.is_overlapping(b) for b in eb] for a in eb]),
                "rotVsEll": bits([[a.is_overlapping(b) for b in eb] for a in rb]),
                "ellVsRot": bits([[a.is_overlapping(b) for b in rb] for a in eb]),
                "rotVsBBox": bits([[a.is_overlapping(b) for b in bbx] for a in rb]),
                "bboxBox": [list(b.box) for b in bbx],
                "bboxPoly": [[int(v) for v in np.asarray(b.polygon).ravel()] for b in bbx[:2]],
                "overlapAny": [rb[i].is_overlapping_with_any(rb[:i] + rb[i + 1:]) for i in range(len(rb))],
                "thicker": [box_json(b.make_box_thicker(3), True) for b in rb[:1]],
                "taller": [box_json(b.make_box_taller(4), True) for b in rb[:1]],
                "ellTaller": [box_json(b.make_box_taller(4), True) for b in eb[:1]],
                "ellThicker": [box_json(b.make_box_thicker(3), False) for b in eb[:1]],
            }
            out["cases"].append(case)
        out["h"] = "h = (h * 31 + v) mod 2^32 over the flat int sequence"
        (fix_dir / "boxes.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    gen(Path(fix_dir), Path(image_path))  # noqa: F821


def _fixture_staff(fix_dir: Path, image_path: Path) -> None:
    """fixturegen/staff.py"""
    """Fixture generator for staffDetection.ts (homr/staff_detection.py pure helpers + a synthetic detect_staff run).

    Usage: python staff.py <fix_dir> <image>   (image unused; everything is synthetic, fixed seeds)
    """
    import base64
    import json
    import pathlib
    import sys
    import zlib

    import cv2
    import numpy as np

    from homr import staff_detection as sd
    from homr.bounding_boxes import RotatedBoundingBox, create_rotated_bounding_box


    def enc(a, dtype):
        a = np.ascontiguousarray(np.asarray(a, dtype=dtype))
        z = zlib.compress(a.tobytes(), 9)
        return {"shape": list(a.shape), "dtype": np.dtype(dtype).name, "zb64": base64.b64encode(z).decode()}


    def rbox(b):
        return {
            "box": [[float(b.box[0][0]), float(b.box[0][1])], [float(b.box[1][0]), float(b.box[1][1])], float(b.box[2])],
            "polygon": [int(v) for v in np.asarray(b.polygon).reshape(-1)],
            "contours": [int(v) for v in np.asarray(b.contours).reshape(-1)],
            "id": int(b.debug_id),
        }


    def rbox_c(b):
        """box + polygon + contours as int32 zb64 (compact)."""
        d = {"box": [[float(b.box[0][0]), float(b.box[0][1])], [float(b.box[1][0]), float(b.box[1][1])], float(b.box[2])],
             "polygon": [int(v) for v in np.asarray(b.polygon).reshape(-1)], "id": int(b.debug_id)}
        c = np.asarray(b.contours).reshape(-1)
        d["contours"] = enc(c, np.int32) if len(c) else None
        return d


    def rbox_box(b):
        return {"box": [[float(b.box[0][0]), float(b.box[0][1])], [float(b.box[1][0]), float(b.box[1][1])], float(b.box[2])]}


    def csum(b):
        c = np.asarray(b.contours).reshape(-1).astype(np.int64)
        w = np.arange(1, len(c) + 1, dtype=np.int64)
        return {"n": int(len(c) // 2), "wsum": int((c * w).sum()), "head": [int(v) for v in c[:8]], "tail": [int(v) for v in c[-8:]]}


    def err(f):
        try:
            return f()
        except Exception as e:  # noqa: BLE001
            return {"error": type(e).__name__}


    def frags_from_lines(lines, shape, thickness=2):
        """lines: [(x1,y1,x2,y2)] -> real RotatedBoundingBoxes via drawn mask + findContours."""
        out = []
        for i, (x1, y1, x2, y2) in enumerate(lines):
            m = np.zeros(shape, np.uint8)
            cv2.line(m, (int(x1), int(y1)), (int(x2), int(y2)), 1, thickness)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            out.append(create_rotated_bounding_box(cs[0], i))
        return out


    def seg_json(s, frag_list):
        ids = {id(f): i for i, f in enumerate(frag_list)}
        return {"id": s.debug_id, "frags": [ids[id(f)] for f in s.staff_fragments],
                "min_x": float(s.min_x), "max_x": float(s.max_x), "min_y": float(s.min_y), "max_y": float(s.max_y)}


    def anchor_json(a, frag_list, full=True):
        ids = {id(f): i for i, f in enumerate(frag_list)}
        lines = [seg_json(s, frag_list) for s in a.staff_lines] if full else \
            [[ids[id(f)] for f in s.staff_fragments] for s in a.staff_lines]
        d = {"symbol": rbox_box(a.symbol), "lines": lines, "avg": float(a.average_unit_size),
             "y_range": [a.y_range.start, a.y_range.stop], "zone": [a.zone.start, a.zone.stop]}
        if full:
            d.update({"unit_sizes": [float(v) for v in a.unit_sizes], "min_y": float(a.min_y), "max_y": float(a.max_y)})
        return d


    def staff_json(s):
        arr = [[p.x, *p.y, p.angle, p.average_unit_size] for p in s.grid]
        return {"grid": enc(arr, np.float64), "n": len(s.grid),
                "min_x": float(s.min_x), "max_x": float(s.max_x), "min_y": float(s.min_y), "max_y": float(s.max_y),
                "avg": float(s.average_unit_size)}


    class NullDebug:
        def write_bounding_boxes_alternating_colors(self, *a, **k):
            pass


    def gen(fix_dir: pathlib.Path, image_path: pathlib.Path) -> None:
        rng = np.random.default_rng(20250611)
        out = {}

        # ---------------- filter_line_peaks ----------------
        cases = []
        for c in range(10):
            n = 140
            norm = rng.normal(0, 1.5, n)
            peaks = []
            pos = int(rng.integers(3, 10))
            while pos < n - 6:
                k = int(rng.choice([2, 3, 4, 5, 5, 5, 6, 7, 10]))
                step = int(rng.integers(6, 10))
                for j in range(k):
                    if pos + j * step < n - 1:
                        peaks.append(pos + j * step)
                pos = peaks[-1] + int(rng.integers(20, 40))
            peaks = sorted(set(peaks))
            for p in peaks:
                norm[p] = float(rng.uniform(1, 18))
            valid, groups = sd.filter_line_peaks(np.array(peaks), norm)
            cases.append({"peaks": peaks, "norm_at_peaks": [float(norm[p]) for p in peaks], "n": n,
                          "valid": [bool(v) for v in valid], "groups": [int(g) for g in groups]})
        # degenerate: a single peak, two peaks, empty
        norm = [float(v) for v in rng.normal(0, 1, 30)]
        for pk in ([7], [7, 9]):
            valid, groups = sd.filter_line_peaks(np.array(pk), np.array(norm))
            cases.append({"peaks": pk, "norm_at_peaks": [norm[p] for p in pk], "n": 30, "valid": [bool(v) for v in valid], "groups": [int(g) for g in groups]})
        cases.append({"peaks": [], "norm_at_peaks": [], "n": 30, "error": err(lambda: sd.filter_line_peaks(np.array([], dtype=int), np.array(norm)))["error"]})
        out["filter_line_peaks"] = cases

        # ---------------- find_horizontal_lines ----------------
        cases = []
        for c in range(5):
            h, w = int(rng.integers(120, 200)), 12
            img = np.zeros((h, w), np.uint8)
            y = int(rng.integers(10, 25))
            us = int(rng.integers(8, 13))
            for s in range(int(rng.integers(1, 3))):
                for k in range(5):
                    img[y + k * us + int(rng.integers(0, 2)), :] = 1
                y += 4 * us + int(rng.integers(25, 40))
                if y + 5 * us >= h:
                    break
            noise = rng.random((h, w)) < 0.03
            img[noise] = 1
            groups = sd.find_horizontal_lines(img, float(us))
            cases.append({"image": enc(img, np.uint8), "unit": float(us),
                          "groups": [[int(v) for v in g] for g in groups]})
        # constant image -> NaN norm -> IndexError
        img = np.zeros((40, 5), np.uint8)
        cases.append({"image": enc(img, np.uint8), "unit": 8.0, "error": err(lambda: sd.find_horizontal_lines(img, 8.0))["error"]})
        out["find_horizontal_lines"] = cases

        # ---------------- init_zone ----------------
        from types import SimpleNamespace
        cases = []
        for c in range(6):
            n = int(rng.integers(1, 6))
            syms = []
            for i in range(n):
                cx = float(rng.uniform(5, 300))
                wd = float(rng.uniform(10, 60))
                syms.append(RotatedBoundingBox(((cx, 100.0), (wd, 50.0), 0), np.array([]), i))
            shape = (200, int(rng.integers(150, 340)))
            r = sd.init_zone([SimpleNamespace(symbol=s) for s in syms], shape)
            cases.append({"symbols": [rbox(s) for s in syms], "shape": list(shape),
                          "zones": [[z.start, z.stop] for z in r]})
        out["init_zone"] = cases

        # ---------------- connect_staff_lines ----------------
        cases = []
        shape = (260, 420)
        for c in range(4):
            lines = []
            base_y = [40, 52, 64, 76, 88]
            for by in base_y[: int(rng.integers(3, 5))]:
                x = int(rng.integers(5, 40))
                slope = float(rng.uniform(-0.03, 0.03))
                while x < 380:
                    ln = int(rng.integers(30, 150))
                    x2 = min(x + ln, 400)
                    lines.append((x, by + slope * (x - 5), x2, by + slope * (x2 - 5)))
                    x = x2 + int(rng.integers(2, 25))
            # same left x, different y (equal bottom_left[0] keys)
            lines.append((200, 150, 260, 150))
            lines.append((200, 160, 260, 161))
            lines.append((200, 170, 260, 171))
            # a duplicate-position short fragment
            lines.append((100, 200, 108, 200))
            idx = rng.permutation(len(lines))
            lines = [lines[i] for i in idx]
            frags = frags_from_lines(lines, shape)
            u = float(rng.choice([10.0, 12.0, 11.0]))
            segs = sd.connect_staff_lines(frags, u)
            cases.append({"frags": [rbox_box(f) for f in frags], "unit": u,
                          "segments": [seg_json(s, frags) for s in segs]})
        out["connect_staff_lines"] = cases

        # ---------------- break_wide_fragments ----------------
        cases = []
        shape = (300, 700)
        for c in range(3):
            wlen = int(rng.integers(230, 330))
            amp = float(rng.uniform(2, 30))
            ph = float(rng.uniform(0, 6))
            x0 = int(rng.integers(5, 100))
            pts = np.array([[x0 + t, 120 + amp * np.sin(ph + t / 70.0)] for t in range(0, wlen, 4)], np.int32)
            m = np.zeros(shape, np.uint8)
            cv2.polylines(m, [pts.reshape(-1, 1, 2)], False, 1, 3)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            fr = [create_rotated_bounding_box(cs[0], 7 + c)]
            # plus a short one (untouched)
            fr.append(create_rotated_bounding_box(np.array([[[10, 10]], [[40, 10]], [[40, 13]], [[10, 13]]], np.int32), 99))
            limit = 100 if c < 2 else 60
            res = sd.break_wide_fragments(fr, limit)
            cases.append({"limit": limit, "frags": [rbox_c(f) for f in fr],
                          "result": [{**rbox_box(f), "id": int(f.debug_id), **csum(f)} for f in res]})
        out["break_wide_fragments"] = cases

        # ---------------- detect_staff on a synthetic page ----------------
        H, W = 420, 350
        img = np.zeros((H, W), np.uint8)
        lines = []
        u = 12
        for top in (60, 250):
            for k in range(5):
                y = top + k * u
                tilt = 0.004
                # gaps at the clef / at barline positions
                xs = [(30, 70), (112, 298), (306, 340)] if top == 60 else [(30, 298), (306, 340)]
                for xa, xb in xs:
                    lines.append((xa, y + tilt * xa, xb, y + tilt * xb))
        for i, (x1, y1, x2, y2) in enumerate(lines):
            if y1 < 200 and x1 > 100:
                continue  # the mask of staff A only has its left part (so the clef-zone scan finds staff B)
            if y1 > 200:  # staff B: the mask has a wider line spacing (13) than the fragments (12)
                k = int(round((y1 - 250) / 12))
                y1 = y2 = 250 + 13 * k
            cv2.line(img, (int(x1), int(round(y1))), (int(x2), int(round(y2))), 1, 2)
        frags = frags_from_lines(lines, (H, W))
        clef = RotatedBoundingBox(((90.0, 84.0), (30.0, 64.0), 0), np.array([]), 0)
        bars = [RotatedBoundingBox(((302.0, 84.0), (5.0, 52.0), 0), np.array([]), 1),
                RotatedBoundingBox(((302.0, 274.0), (5.0, 52.0), 0), np.array([]), 2)]
        trace = {}
        orig_fn = {}
        for name in ("find_staff_anchors", "predict_other_anchors_from_clefs", "find_raw_staffs_by_connecting_line_fragments",
                     "remove_duplicate_staffs", "resample_staffs"):
            orig_fn[name] = getattr(sd, name)

            def wrap(name):
                def f(*a, **k):
                    r = orig_fn[name](*a, **k)
                    trace.setdefault(name, []).append(list(r))
                    return r
                return f
            setattr(sd, name, wrap(name))
        staffs = sd.detect_staff(NullDebug(), img, frags, [clef], bars)
        for k, v in orig_fn.items():
            setattr(sd, k, v)
        fa = trace["find_staff_anchors"]
        out["detect_staff"] = {
            "image": enc(img, np.uint8), "shape": [H, W],
            "frags": [rbox_c(f) for f in frags], "clefs": [rbox_c(clef)], "bars": [rbox_c(b) for b in bars],
            "anchors_clefs": [anchor_json(a, frags) for a in fa[0]],
            "possible_other_clefs": [rbox_box(b) for b in trace["predict_other_anchors_from_clefs"][0]],
            "anchors_other_clefs": [anchor_json(a, frags, False) for a in fa[1]],
            "anchors_bars": [anchor_json(a, frags, False) for a in fa[2]],
            "raw_staffs_with_duplicates": [{"staff_id": s.staff_id, "box": [list(map(float, s.box[0])), list(map(float, s.box[1])), float(s.box[2])],
                                            "lines": [seg_json(l, frags) for l in s.lines],
                                            "n_anchors": len(s.anchors)} for s in trace["find_raw_staffs_by_connecting_line_fragments"][0]],
            "n_raw_staffs": len(trace["remove_duplicate_staffs"][0]),
            "staffs": [staff_json(s) for s in staffs],
        }
        json.dump(out, open(fix_dir / "staff.json", "w"), separators=(",", ":"))
    gen(Path(fix_dir), Path(image_path))  # noqa: F821


def _fixture_notes(fix_dir: Path, image_path: Path) -> None:
    """fixturegen/notes.py"""
    """Fixture generator for tests/homr-detect-notes.spec.ts (real homr + cv2).

    Usage: python notes.py <fix_dir> <image>
    Writes <fix_dir>/notes.json.   (image is unused: all inputs are synthetic with fixed seeds.)
    """
    import base64
    import json
    import pathlib
    import sys
    import zlib

    import cv2
    import numpy as np

    from homr import bar_line_detection as bld
    from homr import brace_dot_detection as bdd
    from homr import note_detection as nd
    from homr.bounding_boxes import BoundingBox, BoundingEllipse, RotatedBoundingBox
    from homr.model import BarLine, Clef, MultiStaff, Note, Staff, StaffPoint, StemDirection


    def enc(a):
        a = np.ascontiguousarray(a)
        return {"shape": list(a.shape), "dtype": str(a.dtype),
                "zb64": base64.b64encode(zlib.compress(a.tobytes(), 9)).decode("ascii")}


    def h32(arr):
        h = 0
        for v in np.asarray(arr).astype(np.int64).ravel().tolist():
            h = (h * 31 + (v & 0xFFFFFFFF)) & 0xFFFFFFFF
        return h


    def fbox(b):
        return [[float(b[0][0]), float(b[0][1])], [float(b[1][0]), float(b[1][1])], float(b[2])]


    def ell_json(e):
        return {"box": fbox(e.box), "id": int(e.debug_id), "np": len(np.asarray(e.polygon).reshape(-1, 2)),
                "hp": h32(e.polygon), "hc": h32(e.contours)}


    CONT = np.array([[[1, 2]], [[3, 4]], [[5, 6]]], dtype=np.int32)


    def mk_mask(rng, h, w, nblobs):
        m = np.zeros((h, w), np.uint8)
        for _ in range(nblobs):
            x, y = int(rng.integers(0, w - 6)), int(rng.integers(0, h - 6))
            m[y:y + int(rng.integers(2, 12)), x:x + int(rng.integers(2, 14))] = 1
        return m


    def mk_staff(x0, x1, ytop, unit, step=20):
        grid = [StaffPoint(float(x), [ytop + k * unit for k in range(5)], 0.0) for x in range(x0, x1 + 1, step)]
        return Staff(grid)


    def gen(fix_dir: pathlib.Path, image_path: pathlib.Path) -> None:
        rng = np.random.default_rng(4242)
        out = {}

        # ---- adjust_bbox (incl. negative / out of range bboxes) + get_center + check_bbox_size
        mask = mk_mask(rng, 40, 50, 14)
        out["mask"] = enc(mask)
        bboxes = [[int(v) for v in rng.integers(-12, 62, size=4)] for _ in range(40)]
        bboxes += [[2, 3, 30, 35], [-5, -5, 20, 20], [10, -10, 70, 30], [-20, 5, -3, 30], [5, 30, 40, 10], [0, 0, 50, 40],
                   [-45, -35, -2, -1], [8, -30, 20, -4]]
        out["adjust"] = []
        for b in bboxes:
            r = nd.adjust_bbox(tuple(b), mask)
            out["adjust"].append([b, [int(v) for v in r]])
        cb = [[int(v) for v in rng.integers(-10, 100, size=4)] for _ in range(30)]
        cb += [[0, 0, 1, 1], [0, 1, 0, 2], [1, 0, 2, 0], [3, 3, 4, 6], [-1, -2, 0, 1]]
        out["center"] = [[b, list(nd.get_center(tuple(b)))] for b in cb]

        mask2 = mk_mask(rng, 90, 80, 30)
        out["mask2"] = enc(mask2)
        out["check"] = []
        for _ in range(40):
            x1, y1 = int(rng.integers(0, 40)), int(rng.integers(0, 40))
            b = [x1, y1, x1 + int(rng.integers(3, 40)), y1 + int(rng.integers(3, 50))]
            u = float(rng.choice([8.0, 10.0, 12.5, 9.75, 15.0]))
            res = nd.check_bbox_size(tuple(b), mask2, u)
            out["check"].append([b, u, [[int(v) for v in r] for r in res]])

        # ---- split_clumps_of_noteheads
        staff = mk_staff(0, 200, 30, 10.0)
        out["split"] = []
        for center, size, ang in [((60.5, 50.2), (14.0, 30.0), 10.0), ((100.0, 45.0), (30.0, 12.0), -5.0),
                                  ((20.25, 70.0), (13.0, 10.0), 0.0), ((140.0, 60.0), (28.0, 28.0), 20.0),
                                  ((30.0, 40.0), (12.9, 21.0), 0.0)]:
            e = BoundingEllipse((center, size, ang), CONT, 7)
            stem = RotatedBoundingBox(((60.0, 40.0), (3.0, 40.0), 0.0), CONT, 1)
            nh = nd.NoteheadWithStem(e, stem, StemDirection.UP)
            res = nd.split_clumps_of_noteheads(nh, mask2, staff)
            out["split"].append({"in": {"box": fbox(e.box)}, "res": [
                {"e": ell_json(r.notehead), "same_stem": r.stem is stem, "dir": int(r.stem_direction.value)} for r in res],
                "same": len(res) == 1 and res[0] is nh})

        # ---- combine_noteheads_with_stems
        nhs, stems = [], []
        for i in range(14):
            cx, cy = float(rng.integers(10, 120)), float(rng.integers(10, 100))
            if i in (3, 4, 5):
                cy = 50.0  # ties on the sort key (stability)
            nhs.append(BoundingEllipse(((cx, cy), (float(rng.integers(8, 16)), float(rng.integers(8, 16))),
                                        float(rng.integers(-30, 30))), CONT, i))
        for i in range(9):
            cx, cy = float(rng.integers(10, 120)), float(rng.integers(10, 100))
            stems.append(RotatedBoundingBox(((cx, cy), (float(rng.integers(2, 5)), float(rng.integers(20, 50))),
                                             float(rng.integers(-8, 8))), CONT, i))
        res = nd.combine_noteheads_with_stems(nhs, stems)
        out["combine"] = {
            "noteheads": [{"box": fbox(e.box), "id": e.debug_id} for e in nhs],
            "stems": [{"box": fbox(s.box), "id": s.debug_id} for s in stems],
            "res": [[next(i for i, e in enumerate(nhs) if e is r.notehead),
                     None if r.stem is None else next(i for i, s in enumerate(stems) if s is r.stem),
                     None if r.stem_direction is None else int(r.stem_direction.value)] for r in res]}

        # ---- add_notes_to_staffs
        mask3 = np.zeros((200, 300), np.uint8)
        staffs = [mk_staff(0, 280, 30, 10.0), mk_staff(0, 280, 120, 10.0)]
        heads = []
        for cx, cy, w, h in [(40, 50, 13, 10), (80, 45, 13, 21), (120, 140, 26, 10), (160, 130, 13, 30), (200, 35, 6, 5),
                             (240, 150, 14, 11), (260, 60, 40, 10), (100, 85, 13, 10), (20, 75, 14, 10)]:
            mask3[cy - h // 2:cy + (h + 1) // 2, cx - w // 2:cx + (w + 1) // 2] = 1
            heads.append(BoundingEllipse(((float(cx), float(cy)), (float(w), float(h)), 0.0), CONT, len(heads)))
        nws = [nd.NoteheadWithStem(h, None, None) for h in heads]
        notes = nd.add_notes_to_staffs(staffs, nws, mask3, mask3)
        out["mask3"] = enc(mask3)
        out["addnotes"] = {
            "heads": [fbox(h.box) for h in heads],
            "staff_y": [[30, 10.0], [120, 10.0]],
            "notes": [{"e": ell_json(n.box), "pos": int(n.position), "center": [float(n.center[0]), float(n.center[1])]}
                      for n in notes],
            "staff_notes": [[next(j for j, n in enumerate(notes) if n is s) for s in st.symbols] for st in staffs]}

        # ---- bar lines
        bm = mk_mask(rng, 30, 40, 8)
        out["barmask"] = enc(bm)
        out["bardilate"] = enc(bld.prepare_bar_line_image(bm))
        bars = []
        for i in range(14):
            bars.append(RotatedBoundingBox(((50.0, 50.0), (float(rng.integers(1, 30)), float(rng.integers(5, 60))), 0.0),
                                           CONT, i))
        unit = 10.0
        bars.append(RotatedBoundingBox(((50.0, 50.0), (20.0, 30.0), 0.0), CONT, 14))  # exactly on both limits
        bars.append(RotatedBoundingBox(((50.0, 50.0), (20.5, 30.0), 0.0), CONT, 15))
        bars.append(RotatedBoundingBox(((50.0, 50.0), (20.0, 29.5), 0.0), CONT, 16))
        res = bld.detect_bar_lines(bars, unit)
        out["bars"] = {"unit": unit, "boxes": [fbox(b.box) for b in bars],
                       "res": [next(i for i, b in enumerate(bars) if b is r) for r in res]}

        # ---- brace dot image
        sym = mk_mask(rng, 60, 40, 10)
        stf = (rng.random((60, 40)) < 0.3).astype(np.uint8)
        sym[:, 5:7] = 1  # a vertical line so that erode/dilate leave something
        out["bd_sym"] = enc(sym)
        out["bd_staff"] = enc(stf)
        out["bd_img"] = enc(bdd.prepare_brace_dot_image(sym, stf))

        # ---- brace helpers
        bst = [mk_staff(0, 300, 100 + 180 * k, 10.0 + k) for k in range(4)]
        for k, s in enumerate(bst):
            s.add_symbol(BarLine(RotatedBoundingBox(((100.0 + 40 * k, s.min_y + 20), (3.0, 40.0), 0.0), CONT, k)))
            s.add_symbol(BarLine(RotatedBoundingBox(((250.0, s.min_y + 20), (3.0, 40.0), 0.0), CONT, k)))
            s.add_symbol(BarLine(RotatedBoundingBox(((175.0, 200.0 + 10 * k), (3.0, 100.0), 0.0), CONT, k)))
            s.add_symbol(Clef(BoundingBox([5, int(s.min_y), 25, int(s.max_y)], CONT, k)))
        sizes = [(14.0, 300.0), (8.0, 120.0), (14.0, 160.0), (40.0, 300.0), (6.0, 250.0), (10.0, 80.0), (12.0, 400.0)]
        centers = [(8.0, 190.0), (101.0, 220.0), (175.0, 190.0), (60.0, 370.0), (250.0, 380.0), (30.0, 500.0), (140.0, 560.0)]
        bd = [RotatedBoundingBox((c, s, 0.0), CONT, i) for i, (c, s) in enumerate(zip(centers, sizes))]
        idx = lambda lst, x: next(i for i, v in enumerate(lst) if v is x)
        tall = bdd._filter_for_tall_elements(bd, bst)
        out["brace"] = {
            "staffs": [[s.min_y, s.average_unit_size] for s in bst],
            "bd": [fbox(b.box) for b in bd],
            "tall": [idx(bd, t) for t in tall],
            "bar": [[[idx(bd, c) for c in bdd._get_connections_between_staffs_at_bar_lines(bst[i], bst[j], bd)]
                     for j in range(4)] for i in range(4)],
            "clef": [[[idx(bd, c) for c in bdd._get_connections_between_staffs_at_clefs(bst[i], bst[j], bd)]
                      for j in range(4)] for i in range(4)],
            "line": [[[idx(bd, c) for c in bdd._get_connections_between_staffs_at_lines(bst[i], bst[j], bd)]
                      for j in range(4)] for i in range(4)],
            "all01": [idx(bd, c) for c in bdd._get_connections_between_staffs(bst[0], bst[1], bd)],
        }
        ms = [MultiStaff([bst[0], bst[1]], [bd[0]]), MultiStaff([bst[2]], []), MultiStaff([bst[3], bst[2]], [bd[1]]),
              MultiStaff([bst[1], bst[2]], [bd[0], bd[3]])]
        merged = bdd._merge_multi_staff_if_they_share_a_staff(ms)
        ser = lambda m: {"staffs": [idx(bst, s) for s in m.staffs], "connections": [idx(bd, c) for c in m.connections]}
        out["brace"]["merged"] = [ser(m) for m in merged]
        # a case without sharing + grandstaffs of 3 and 4 staffs
        ms2 = [MultiStaff([bst[0], bst[1]], [bd[0]]), MultiStaff([bst[2], bst[3]], [bd[1]])]
        out["brace"]["merged2"] = [ser(m) for m in bdd._merge_multi_staff_if_they_share_a_staff(ms2)]
        gs = bdd._create_grandstaffs([MultiStaff(bst[:3], [bd[0]]), MultiStaff(bst, [bd[1]]), MultiStaff([bst[0]], [])])
        out["brace"]["grand"] = [[[int(s.is_grandstaff), len(s.grid), len(s.symbols), s.min_y, float(s.average_unit_size)]
                                  for s in m.staffs] for m in gs]
        # full find_braces on a dedicated set (symbols reset: only the three connection kinds above matter)
        fb = bdd.find_braces_brackets_and_grand_staff_lines(None, bst, bd)
        out["brace"]["find"] = [{"staffs": [idx(bst, s) for s in m.staffs] if all(any(s is t for t in bst) for s in m.staffs) else None,
                                 "n": len(m.staffs), "grand": [int(s.is_grandstaff) for s in m.staffs],
                                 "connections": [idx(bd, c) for c in m.connections]} for m in fb]

        (pathlib.Path(fix_dir) / "notes.json").write_text(json.dumps(out, separators=(",", ":")))
    gen(Path(fix_dir), Path(image_path))  # noqa: F821


_THIS_DIR = str(Path(__file__).resolve().parent)
FIXTURE_GENERATORS: list = [
    ("contours", _fixture_contours),
    ("rotated", _fixture_rotated),
    ("ellipse", _fixture_ellipse),
    ("lapack", _fixture_lapack),
    ("np_morph", _fixture_np_morph),
    ("model", _fixture_model),
    ("boxes", _fixture_boxes),
    ("staff", _fixture_staff),
    ("notes", _fixture_notes),
]
# ---- end fixture generators


def enc(a: np.ndarray) -> dict[str, Any]:
    a = np.ascontiguousarray(a)
    return {"shape": list(a.shape), "dtype": str(a.dtype), "zb64": base64.b64encode(zlib.compress(a.tobytes(), 9)).decode()}


def run_fixtures(fix_dir: Path, image: Path) -> None:
    fix_dir.mkdir(parents=True, exist_ok=True)
    for name, _gen in FIXTURE_GENERATORS:
        # fresh subprocess per generator: cv::theRNG starts from its default state
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--one-fixture", name, str(fix_dir), str(image)],
            check=True,
        )
    print("fixtures ->", fix_dir)


def main() -> None:
    argv = sys.argv[1:]
    if argv and argv[0] == "--one-fixture":
        name, fix_dir, image = argv[1], Path(argv[2]), Path(argv[3])
        for n, gen in FIXTURE_GENERATORS:
            if n == name:
                gen(fix_dir, image)
                return
        sys.exit(f"unknown fixture generator {name}")
    if argv and argv[0] == "--fixtures":
        run_fixtures(Path(argv[1]), Path(argv[2]))
        return
    if len(argv) != 2:
        sys.exit("usage: dump_homr_detect.py <image> <outDir> | --fixtures <fixDir> <image>")
    dump(Path(argv[0]).resolve(), Path(argv[1]))


if __name__ == "__main__":
    main()
