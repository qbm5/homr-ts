"""
Reference dump for porting homr's stage (c) (staff crop, dewarp, canvas, transformer
inputs/outputs; homr/staff_parsing.py::parse_staffs) to TypeScript at bit-exact parity.

The installed homr package is NOT edited. Everything is recorded by runtime
monkeypatches that forward to the real functions and never change behaviour; all
patches are restored afterwards.

    python dump_homr_staff.py <image> <outRoot> [--name <stem>]
    python dump_homr_staff.py --fixtures tests/fixtures/homr-staff [name ...]   # regenerate unit-test fixtures

Runs homr's normal process_image (CPU, title OCR stubbed -> "", XmlGeneratorArguments(None,
None, None), selected_staff -1) and writes <outRoot>/<stem>/ (meta.json, page.u8,
s<i>_<key>.u8, homr.musicxml) plus <outRoot>/vocab.json (token -> index per head).
See the brief / meta.json for the exact schema.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import tempfile
import traceback
from concurrent.futures import Future
from pathlib import Path
from time import perf_counter
from typing import Any

sys.dont_write_bytecode = True

HEADS = ("rhythm", "pitch", "lift", "articulation", "position")


def num(v: Any) -> Any:
    """numpy scalar / python number -> json number (ints stay ints)."""
    import numpy as np

    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return float(v)


def numlist(a: Any) -> Any:
    import numpy as np

    arr = np.asarray(a)
    return [numlist(x) for x in arr] if arr.ndim > 0 else num(arr.item())


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class Ctx:
    """Mutable recording state shared by all wrappers."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.page: dict[str, Any] | None = None
        self.multi_staffs: list[Any] | None = None
        self.ensured: dict[str, Any] | None = None
        self.region_centers: list[Any] | None = None
        self.staffs: list[dict[str, Any]] = []
        self.cur: dict[str, Any] | None = None
        self.n_sys = 1
        self.warnings: list[str] = []
        # per-staff transient state
        self.resize_calls = 0
        self.crop_calls = 0
        self.round_calls = 0
        self.dewarp_calls = 0
        self.canvas_calls = 0
        self.black: dict[str, Any] | None = None  # active remove_black_contours recording
        self.iter_events: list[Any] | None = None  # active per-simplex event list
        self.in_dewarp_rec: dict[str, Any] | None = None

    def image(self, arr: Any, name: str) -> dict[str, Any]:
        import numpy as np

        assert arr.dtype == np.uint8 and arr.ndim == 2, (name, arr.dtype, arr.shape)
        data = np.ascontiguousarray(arr).tobytes()
        (self.out / name).write_bytes(data)
        return {"file": name, "width": int(arr.shape[1]), "height": int(arr.shape[0]), "sha256": sha(data)}

    def staff_image(self, arr: Any, key: str) -> dict[str, Any]:
        assert self.cur is not None
        return self.image(arr, f"s{self.cur['index']}_{key}.u8")


def staff_json(s: Any) -> dict[str, Any]:
    return {
        "grid": [
            {"x": float(p.x), "y": [float(v) for v in p.y], "unit": float(p.average_unit_size)}
            for p in s.grid
        ],
        "minX": float(s.min_x),
        "maxX": float(s.max_x),
        "minY": float(s.min_y),
        "maxY": float(s.max_y),
        "averageUnitSize": float(s.average_unit_size),
        "isGrandstaff": bool(s.is_grandstaff),
    }


def ms_json(ms: Any) -> dict[str, Any]:
    return {"staffs": [staff_json(s) for s in ms.staffs]}


class ForwardProxy:
    """Forwards everything to the wrapped module; subclasses override selected attributes."""

    def __init__(self, mod: Any) -> None:
        object.__setattr__(self, "_mod", mod)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._mod, name)


def run_image(args: argparse.Namespace) -> int:
    import cv2
    import numpy as np
    import onnxruntime as ort

    ort.set_default_logger_severity(3)

    import homr.constants as constants
    import homr.main as homr_main
    import homr.staff_dewarping as sd
    import homr.staff_parsing as sp
    import homr.staff_parsing_tromr as tromr
    from homr.main import ProcessingConfig, process_image
    from homr.music_xml_generator import XmlGeneratorArguments
    from homr.transformer.configs import Config
    from homr.transformer.staff2score import Staff2Score

    src = Path(args.image).resolve()
    stem = args.name or src.stem
    root = Path(args.out_root).resolve()
    out = root / stem
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # ---- vocab (token -> index) and unique inverses
    cfg = Config()
    vocabs = {
        "rhythm": cfg.rhythm_vocab,
        "pitch": cfg.pitch_vocab,
        "lift": cfg.lift_vocab,
        "articulation": cfg.articulation_vocab,
        "position": cfg.position_vocab,
    }
    inverse: dict[str, dict[str, int]] = {}
    for head, v in vocabs.items():
        inv = {tok: int(idx) for tok, idx in v.items()}
        assert len(inv) == len(v) and len(set(inv.values())) == len(inv), f"vocab {head} not 1:1"
        inverse[head] = inv
    (root / "vocab.json").write_text(
        json.dumps({h: inverse[h] for h in HEADS}, indent=1), encoding="utf-8"
    )

    # work dir keeps homr's side files away from the source image
    work_dir = Path(tempfile.mkdtemp(prefix="dump_homr_staff_"))
    work_image = work_dir / ("input" + src.suffix)
    shutil.copyfile(src, work_image)

    ctx = Ctx(out)
    restores: list[Any] = []

    def patch(obj: Any, name: str, new: Any) -> Any:
        old = obj.__dict__[name] if hasattr(obj, "__dict__") and name in obj.__dict__ else getattr(obj, name)
        setattr(obj, name, new)
        restores.append((obj, name, old))
        return old

    def note_error(rec: dict[str, Any] | None, e: BaseException) -> None:
        if rec is not None and rec.get("error") is None:
            rec["error"] = f"{type(e).__name__}: {e}"

    # ======================================================================
    # staff_parsing (sp) module globals
    # ======================================================================
    o_ensure = sp._ensure_same_number_of_staffs

    def w_ensure(staffs: Any, image: Any) -> Any:
        ctx.multi_staffs = [ms_json(m) for m in staffs]
        before = list(staffs)
        res = o_ensure(staffs, image)
        if res is staffs:
            branch = "same"
        elif len(before) > 2 and len(res) == len(before) - 1 and all(
            a is b for a, b in zip(res, before[1:])
        ):
            branch = "dropFirst"
        elif len(before) > 2 and len(res) == len(before) - 1 and all(
            a is b for a, b in zip(res, before[:-1])
        ):
            branch = "dropLast"
        else:
            branch = "breakApart"
        ctx.ensured = {"branch": branch, "multiStaffs": [ms_json(m) for m in res], "numberOfVoices": None}
        ctx.n_sys = max(1, len(res))
        return res

    patch(sp, "_ensure_same_number_of_staffs", w_ensure)

    o_nvoices = sp._get_number_of_voices

    def w_nvoices(staffs: Any) -> Any:
        r = o_nvoices(staffs)
        assert ctx.ensured is not None
        ctx.ensured["numberOfVoices"] = int(r)
        return r

    patch(sp, "_get_number_of_voices", w_nvoices)

    O_Regions = sp.StaffRegions

    class RecRegions(O_Regions):  # type: ignore[valid-type, misc]
        def __init__(self, staffs: Any) -> None:
            super().__init__(staffs)
            ctx.region_centers = [[float(a), float(b)] for a, b in self.centers]

    patch(sp, "StaffRegions", RecRegions)

    o_psi = sp.parse_staff_image

    def w_psi(debug: Any, index: int, staff: Any, image: Any, regions: Any, config: Any) -> Any:
        n_sys = ctx.n_sys
        rec: dict[str, Any] = {
            "index": int(index),
            "voice": int(index) // n_sys,
            "system": int(index) % n_sys,
            "input": staff_json(staff),
        }
        ensured = ctx.ensured
        assert ensured is not None
        # identity check: the staff must be ensured.multiStaffs[system].staffs[voice] (checked by geometry)
        assert rec["input"] == ensured["multiStaffs"][rec["system"]]["staffs"][rec["voice"]], "staff identity"
        ctx.cur = rec
        ctx.resize_calls = ctx.crop_calls = ctx.round_calls = ctx.dewarp_calls = ctx.canvas_calls = 0
        t0 = perf_counter()
        try:
            res = o_psi(debug, index, staff, image, regions, config)
        finally:
            rec["parseStaffImageMs"] = (perf_counter() - t0) * 1000
            ctx.staffs.append(rec)
            ctx.cur = None
        return res

    patch(sp, "parse_staff_image", w_psi)

    o_calc_region = sp._calculate_region

    def w_calc_region(staff: Any, regions: Any) -> Any:
        r = o_calc_region(staff, regions)
        assert ctx.cur is not None
        ctx.cur["region"] = [int(v) for v in r]
        return r

    patch(sp, "_calculate_region", w_calc_region)

    o_canvas_size = sp.get_tr_omr_canvas_size

    def w_canvas_size(*a: Any, **kw: Any) -> Any:
        r = o_canvas_size(*a, **kw)
        assert ctx.cur is not None
        ctx.canvas_calls += 1
        if ctx.canvas_calls == 1:
            ctx.cur["imageDimensions"] = [int(r[0]), int(r[1])]
            region = ctx.cur["region"]
            ctx.cur["scalingFactor"] = float(r[1] / (region[3] - region[1]))
        return r

    patch(sp, "get_tr_omr_canvas_size", w_canvas_size)

    o_crop = sp.crop_image_and_return_new_top

    def w_crop(image: Any, x1: Any, y1: Any, x2: Any, y2: Any) -> Any:
        crop, top = o_crop(image, x1, y1, x2, y2)
        cur = ctx.cur
        assert cur is not None
        ctx.crop_calls += 1
        if ctx.crop_calls == 1:
            cur["regionStep1"] = [float(v) for v in (x1, y1, x2, y2)]
            cur["topLeft1"] = [int(v) for v in top]
            cur["crop1"] = ctx.staff_image(crop, "crop1")
        elif ctx.crop_calls == 2:
            cur["regionStep2"] = [float(v) for v in (x1, y1, x2, y2)]
            cur["topLeft2"] = [int(v) for v in top]
            cur["crop2"] = ctx.staff_image(crop, "crop2")
        else:
            ctx.warnings.append("unexpected extra crop_image_and_return_new_top call")
        return crop, top

    patch(sp, "crop_image_and_return_new_top", w_crop)

    o_dewarp_staff = sp._dewarp_staff

    def w_dewarp_staff(staff: Any, dewarp: Any, region: Any, scaling: Any) -> Any:
        res = o_dewarp_staff(staff, dewarp, region, scaling)
        cur = ctx.cur
        assert cur is not None
        if dewarp is None and "transformedStaff" not in cur:
            cur["topLeftScaled"] = [float(v) for v in region]
            assert float(scaling) == cur["scalingFactor"], "scaling factor mismatch"
            cur["transformedStaff"] = staff_json(res)
            cur["_transformedObj"] = res
        else:
            ctx.warnings.append("unexpected extra _dewarp_staff call (debug path?)")
        return res

    patch(sp, "_dewarp_staff", w_dewarp_staff)

    o_dewarp_staff_image = sp.dewarp_staff_image

    def w_dewarp_staff_image(image: Any, staff: Any, index: int, debug: Any) -> Any:
        cur = ctx.cur
        assert cur is not None
        drec: dict[str, Any] = {
            "ok": False,
            "error": None,
            "spanPoints": [],
            "optimalPoints": [],
            "srcPoints": [],
            "dstPoints": [],
            "subdivRect": None,
            "triangleList": [],
            "simplices": [],
            "affine": [],
            "warp": [],
        }
        cur["dewarp"] = drec
        ctx.in_dewarp_rec = drec
        try:
            res = o_dewarp_staff_image(image, staff, index, debug)
        except BaseException as e:  # homr itself catches Exception; anything else is fatal
            note_error(drec, e)
            raise
        finally:
            ctx.in_dewarp_rec = None
        drec["ok"] = bool(res.tform is not None and drec["error"] is None)
        if res.tform is None and drec["error"] is None:
            drec["error"] = "unknown (tform is None without a recorded exception)"
        return res

    patch(sp, "dewarp_staff_image", w_dewarp_staff_image)

    o_black = sp.remove_black_contours_at_edges_of_image

    def w_black(gray: Any, unit_size: Any) -> Any:
        cur = ctx.cur
        assert cur is not None
        cur["averageUnitSize"] = float(unit_size)
        brec: dict[str, Any] = {"threshold": None, "entries": []}
        ctx.black = brec
        try:
            res = o_black(gray, unit_size)
        finally:
            ctx.black = None
        thr = brec["threshold"]
        rects = []
        for e in brec["entries"]:
            x, y, w, h = e["rect"]
            if e["mean"] is not None:
                kind = "dark" if e["mean"] < 127 else "cleared"
            else:
                kind = "small" if (w < thr or h < thr) else "notEdge"
            rects.append([x, y, w, h, kind])
        cur["blackContours"] = {"threshold": float(thr) if thr is not None else None, "rects": rects}
        cur["blackRemoved"] = ctx.staff_image(res, "blackRemoved")
        return res

    patch(sp, "remove_black_contours_at_edges_of_image", w_black)

    o_threshold_fn = constants.black_spot_removal_threshold

    def w_threshold_fn(unit_size: Any) -> Any:
        r = o_threshold_fn(unit_size)
        if ctx.black is not None:
            ctx.black["threshold"] = float(r)
        return r

    patch(constants, "black_spot_removal_threshold", w_threshold_fn)

    o_tromr = sp.parse_staff_tromr

    def w_tromr(staff: Any, staff_image: Any, config: Any) -> Any:
        cur = ctx.cur
        assert cur is not None
        assert staff is cur.get("_transformedObj"), "tromr staff is not the transformed staff"
        cur["isGrandstaff"] = bool(staff.is_grandstaff)
        return o_tromr(staff=staff, staff_image=staff_image, config=config)

    patch(sp, "parse_staff_tromr", w_tromr)

    # ---- cv2 / np proxies in sp
    class SpCv2(ForwardProxy):
        def resize(self, src_: Any, dsize: Any, *a: Any, **kw: Any) -> Any:
            r = cv2.resize(src_, dsize, *a, **kw)
            if ctx.cur is not None:
                ctx.resize_calls += 1
                if ctx.resize_calls == 1:
                    ctx.cur["resized"] = ctx.staff_image(r, "resized")
                    ctx.cur["_resizeDsize"] = [int(dsize[0]), int(dsize[1])]
            return r

        def findContours(self, *a: Any, **kw: Any) -> Any:
            r = cv2.findContours(*a, **kw)
            return r

        def boundingRect(self, cnt: Any) -> Any:
            r = cv2.boundingRect(cnt)
            if ctx.black is not None:
                ctx.black["entries"].append({"rect": [int(v) for v in r], "mean": None})
            return r

    class SpNp(ForwardProxy):
        def round(self, *a: Any, **kw: Any) -> Any:
            r = np.round(*a, **kw)
            if ctx.cur is not None:
                ctx.round_calls += 1
                if ctx.round_calls == 1:
                    ctx.cur["regionScaled"] = [float(v) for v in r]
            return r

        def mean(self, *a: Any, **kw: Any) -> Any:
            r = np.mean(*a, **kw)
            if ctx.black is not None and ctx.black["entries"]:
                ctx.black["entries"][-1]["mean"] = float(r)
            return r

    patch(sp, "cv2", SpCv2(cv2))
    patch(sp, "np", SpNp(np))

    # ======================================================================
    # staff_dewarping (sd)
    # ======================================================================
    o_span = sd.calculate_span_and_optimal_points

    def w_span(staff: Any, image: Any) -> Any:
        drec = ctx.in_dewarp_rec
        try:
            span, opt = o_span(staff, image)
        except BaseException as e:
            note_error(drec, e)
            raise
        if drec is not None:
            drec["spanPoints"] = [[[num(p[0]), num(p[1])] for p in line] for line in span]
            drec["optimalPoints"] = [[[num(p[0]), num(p[1])] for p in line] for line in opt]
        return span, opt

    patch(sd, "calculate_span_and_optimal_points", w_span)

    o_calc_dewarp = sd.calculate_dewarp_transformation

    def w_calc_dewarp(image: Any, source: Any, destination: Any) -> Any:
        try:
            return o_calc_dewarp(image, source, destination)
        except BaseException as e:
            note_error(ctx.in_dewarp_rec, e)
            raise

    patch(sd, "calculate_dewarp_transformation", w_calc_dewarp)

    PAT = sd.PiecewiseAffineTransform
    o_estimate = PAT.estimate

    def w_estimate(self: Any, src_: Any, dst_: Any) -> Any:
        drec = ctx.in_dewarp_rec
        if drec is not None:
            drec["srcPoints"] = numlist(src_)
            drec["dstPoints"] = numlist(dst_)
        try:
            return o_estimate(self, src_, dst_)
        except BaseException as e:
            note_error(drec, e)
            raise
        finally:
            tri = getattr(self, "triangulation", None)
            if drec is not None and tri is not None and tri.simplices is not None:
                drec["simplices"] = [[int(v) for v in s] for s in tri.simplices]
                drec["affine"] = [
                    None if m is None else [float(v) for v in np.asarray(m).reshape(-1)]
                    for m in self.affine_matrices
                ]

    patch(PAT, "estimate", w_estimate)

    class RecSimplices(np.ndarray):  # type: ignore[type-arg]
        """Same data; iteration announces each simplex index (loop-boundary marker)."""

        _begin: Any = None

        def __iter__(self) -> Any:
            base = np.asarray(self)
            for i in range(base.shape[0]):
                if self._begin is not None:
                    self._begin(i)
                yield base[i]

    o_warp = PAT.warp_image

    def w_warp(self: Any, image: Any, fill_color: int = 1, order: int = 1) -> Any:
        drec = ctx.in_dewarp_rec or (ctx.cur or {}).get("dewarp")
        tri = self.triangulation
        if drec is None or tri is None or tri.simplices is None:
            return o_warp(self, image, fill_color, order)
        orig_simplices = tri.simplices
        state: dict[str, Any] = {"idx": None}
        warps: list[dict[str, Any]] = []

        def finalize() -> None:
            idx = state["idx"]
            if idx is None:
                return
            ev = ctx.iter_events or []
            ctx.iter_events = None
            bboxes = [e for e in ev if e[0] == "bbox"]
            entry: dict[str, Any] = {
                "skip": None,
                "srcRect": None,
                "dstRect": None,
                "warpMat": None,
                "dstCroppedSha": None,
                "maskSha": None,
            }
            if len(bboxes) >= 2:
                entry["srcRect"] = bboxes[0][1]
                entry["dstRect"] = bboxes[1][1]
            kinds = [e[0] for e in ev]
            if not ev:
                entry["skip"] = "noMatrix" if self.affine_matrices[idx] is None else "degenerate"
            elif kinds == ["bbox", "bbox"]:
                r1, r2 = bboxes[0][1], bboxes[1][1]
                entry["skip"] = (
                    "emptyRect" if (r1[2] <= 0 or r1[3] <= 0 or r2[2] <= 0 or r2[3] <= 0) else "croppedDegenerate"
                )
            else:
                for e in ev:
                    if e[0] == "affineError":
                        entry["skip"] = "affineError"
                    elif e[0] == "affine":
                        entry["warpMat"] = e[1]
                    elif e[0] == "warp":
                        entry["dstCroppedSha"] = e[1]
                    elif e[0] == "mask":
                        entry["maskSha"] = e[1]
                if entry["skip"] is None:
                    if "warp" not in kinds:
                        entry["skip"] = "emptySrc"
                    elif "where" not in kinds:
                        entry["skip"] = "clipped"
            warps.append(entry)
            state["idx"] = None

        def begin(i: int) -> None:
            finalize()
            state["idx"] = i
            ctx.iter_events = []

        rec_arr = np.asarray(orig_simplices).view(RecSimplices)
        rec_arr._begin = begin
        tri.simplices = rec_arr
        try:
            res = o_warp(self, image, fill_color, order)
            finalize()
        finally:
            tri.simplices = orig_simplices
            ctx.iter_events = None
        drec["warp"] = warps
        return res

    patch(PAT, "warp_image", w_warp)

    SD = sd.StaffDewarping
    o_sd_dewarp = SD.dewarp

    def w_sd_dewarp(self: Any, image: Any, fill_color: int = 1, order: int = 1) -> Any:
        res = o_sd_dewarp(self, image, fill_color, order)
        if ctx.cur is not None:
            ctx.cur["dewarped"] = ctx.staff_image(res, "dewarped")
        return res

    patch(SD, "dewarp", w_sd_dewarp)

    class SubdivProxy:
        def __init__(self, rect: Any) -> None:
            self._s = cv2.Subdiv2D(rect)
            if ctx.in_dewarp_rec is not None:
                ctx.in_dewarp_rec["subdivRect"] = [int(v) for v in rect]

        def __getattr__(self, name: str) -> Any:
            return getattr(self._s, name)

        def getTriangleList(self) -> Any:
            r = self._s.getTriangleList()
            if ctx.in_dewarp_rec is not None:
                ctx.in_dewarp_rec["triangleList"] = [[float(v) for v in t] for t in np.asarray(r)]
            return r

    class SdCv2(ForwardProxy):
        def Subdiv2D(self, rect: Any) -> Any:
            return SubdivProxy(rect)

        def boundingRect(self, pts: Any) -> Any:
            r = cv2.boundingRect(pts)
            if ctx.iter_events is not None:
                ctx.iter_events.append(("bbox", [int(v) for v in r]))
            return r

        def getAffineTransform(self, s_: Any, d_: Any) -> Any:
            try:
                r = cv2.getAffineTransform(s_, d_)
            except BaseException:
                if ctx.iter_events is not None:
                    ctx.iter_events.append(("affineError", None))
                raise
            if ctx.iter_events is not None:
                ctx.iter_events.append(("affine", [float(v) for v in np.asarray(r).reshape(-1)]))
            return r

        def warpAffine(self, *a: Any, **kw: Any) -> Any:
            r = cv2.warpAffine(*a, **kw)
            if ctx.iter_events is not None:
                ctx.iter_events.append(("warp", sha(np.ascontiguousarray(r).tobytes())))
            return r

        def fillConvexPoly(self, img: Any, *a: Any, **kw: Any) -> Any:
            r = cv2.fillConvexPoly(img, *a, **kw)
            if ctx.iter_events is not None:
                ctx.iter_events.append(("mask", sha(np.ascontiguousarray(img).tobytes())))
            return r

    class SdNp(ForwardProxy):
        def where(self, *a: Any, **kw: Any) -> Any:
            r = np.where(*a, **kw)
            if ctx.iter_events is not None:
                ctx.iter_events.append(("where", None))
            return r

    patch(sd, "cv2", SdCv2(cv2))
    patch(sd, "np", SdNp(np))

    # ======================================================================
    # Staff2Score.predict
    # ======================================================================
    o_predict = Staff2Score.predict

    def w_predict(self: Any, image: Any) -> Any:
        cur = ctx.cur
        assert cur is not None
        assert image.shape == (256, 1280) and image.dtype == np.uint8 and image.ndim == 2, (
            image.shape,
            image.dtype,
        )
        cur["canvas"] = ctx.staff_image(image, "canvas")
        net = self.decoder.net
        runs = {"n": 0}
        o_run = net.run_with_iobinding

        def counting_run(*a: Any, **kw: Any) -> Any:
            runs["n"] += 1
            return o_run(*a, **kw)

        net.run_with_iobinding = counting_run
        t0 = perf_counter()
        try:
            res = o_predict(self, image)
        finally:
            cur["predictMs"] = (perf_counter() - t0) * 1000
            try:
                del net.run_with_iobinding
            except AttributeError:
                pass
        toks = []
        strs = []
        for s in res:
            row = [getattr(s, h) for h in HEADS]
            strs.append(row)
            toks.append([inverse[h][v] for h, v in zip(HEADS, row)])
        cur["tokens"] = toks
        cur["tokenStrings"] = strs
        cur["numSteps"] = runs["n"]
        max_len = self.config.max_seq_len
        if runs["n"] == len(res) + 1:
            cur["eos"] = True
        elif runs["n"] == len(res) == max_len:
            cur["eos"] = False
        else:
            raise RuntimeError(f"inconsistent decoder run count {runs['n']} vs {len(res)} symbols")
        return res

    patch(Staff2Score, "predict", w_predict)

    # ======================================================================
    # homr.main: parse_staffs (page capture), title stub
    # ======================================================================
    o_parse_staffs = homr_main.parse_staffs

    def w_parse_staffs(debug: Any, staffs: Any, image: Any, *a: Any, **kw: Any) -> Any:
        assert image.dtype == np.uint8 and image.ndim == 2, (image.dtype, image.shape)
        ctx.page = ctx.image(image, "page.u8")
        return o_parse_staffs(debug, staffs, image, *a, **kw)

    patch(homr_main, "parse_staffs", w_parse_staffs)

    def no_title(*_a: Any, **_kw: Any) -> Future[str]:
        f: Future[str] = Future()
        f.set_result("")
        return f

    patch(homr_main, "detect_title", no_title)

    # ======================================================================
    # run
    # ======================================================================
    xml_args = XmlGeneratorArguments(large_page=None, metronome=None, tempo=None)
    config = ProcessingConfig(
        enable_debug=False,
        enable_cache=False,
        write_staff_positions=False,
        read_staff_positions=False,
        selected_staff=-1,
        use_gpu_inference=False,
    )
    error: str | None = None
    t0 = perf_counter()
    try:
        process_image(str(work_image), config, xml_args)
    except BaseException as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    total_ms = (perf_counter() - t0) * 1000

    # restore every patch (reverse order)
    for obj, name, old in reversed(restores):
        setattr(obj, name, old)

    xml_src = work_image.with_suffix(".musicxml")
    eol = None
    if xml_src.exists():
        data = xml_src.read_bytes()
        (out / "homr.musicxml").write_bytes(data)
        eol = "\r\n" if b"\r\n" in data else "\n"

    staffs_out = []
    for rec in sorted(ctx.staffs, key=lambda r: r["index"]):
        rec.pop("_transformedObj", None)
        rec.pop("_resizeDsize", None)
        staffs_out.append(rec)

    meta = {
        "image": str(src),
        "versions": {
            "homr": importlib.metadata.version("homr"),
            "cv2": cv2.__version__,
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
            "python": platform.python_version(),
        },
        "page": ctx.page,
        "selectedStaff": -1,
        "multiStaffs": ctx.multi_staffs,
        "ensured": ctx.ensured,
        "regionCenters": ctx.region_centers,
        "staffs": staffs_out,
        "musicxml": "homr.musicxml" if eol else None,
        "eol": eol,
        "timings": {"totalMs": total_ms, "predictMs": [s.get("predictMs") for s in staffs_out]},
        "warnings": ctx.warnings,
    }
    if error:
        meta["error"] = error
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    shutil.rmtree(work_dir, ignore_errors=True)

    # ---- sanity summary
    print(f"== {stem}: {total_ms/1000:.1f}s  branch={ctx.ensured and ctx.ensured['branch']}  error={error}")
    for s in staffs_out:
        d = s.get("dewarp", {})
        skips: dict[str, int] = {}
        for w in d.get("warp", []):
            if w["skip"]:
                skips[w["skip"]] = skips.get(w["skip"], 0) + 1
        print(
            f"  staff {s['index']} v{s['voice']} s{s['system']}: canvas={s['canvas']['height']}x{s['canvas']['width']}"
            f" tris={len(d.get('triangleList', []))} simplices={len(d.get('simplices', []))}"
            f" skipped={skips} dewarpOk={d.get('ok')} err={d.get('error')}"
            f" tokens={len(s['tokens'])} steps={s['numSteps']} eos={s['eos']} predictMs={s['predictMs']:.0f}"
        )
    for w in ctx.warnings:
        print("  WARNING:", w)
    return 1 if error else 0


# ---------------------------------------------------------------------------
# Unit-test fixture generators (tests/fixtures/homr-staff/*.json).
# Each generator is kept verbatim as source and executed in its own module
# namespace, so their private helpers cannot collide. Each writes <name>.json
# into the given directory; run with --fixtures tests/fixtures/homr-staff
# (resize/contours read Sheets/test1.png + test2.png from the repo).
# ---------------------------------------------------------------------------

FIXTURE_GENERATORS: dict[str, str] = {}

FIXTURE_GENERATORS['resize'] = r'''
"""Fixture generator for cvResizeLinear (cv2.resize INTER_LINEAR, uint8 1ch).

Synthetic sources come from a mulberry32 PRNG replicated in the TS spec
(only parameters are stored). Page cases read Sheets/test1.png, test2.png.
"""
import base64, hashlib, json, os, random, sys, zlib
import cv2
import numpy as np

M = 0xFFFFFFFF


def imul(a, b):
    return (a * b) & M


class Mulberry32:
    def __init__(self, seed):
        self.a = seed & M

    def next(self):
        self.a = (self.a + 0x6D2B79F5) & M
        t = self.a
        t = imul(t ^ (t >> 15), t | 1)
        t = (t ^ ((t + imul(t ^ (t >> 7), t | 61)) & M)) & M
        return (t ^ (t >> 14)) & M


def make_image(kind, seed, w, h):
    rng = Mulberry32(seed)
    if kind == 'noise':
        img = np.empty(w * h, np.uint8)
        for i in range(w * h):
            img[i] = rng.next() >> 24
        return img.reshape(h, w)
    if kind == 'ramp':
        y, x = np.mgrid[0:h, 0:w].astype(np.int64)
        return ((x * 7 + y * 13 + ((x * y) >> 3)) & 255).astype(np.uint8)
    # scan-like: white page, dark lines and blobs
    img = np.full((h, w), 255, np.uint8)
    count = 4 + rng.next() % 40
    for _ in range(count):
        t = rng.next() % 3
        if t == 0:  # horizontal line
            y = rng.next() % h; x0 = rng.next() % w; ln = rng.next() % w + 1
            th = 1 + rng.next() % 2; v = rng.next() % 80
            img[y:y + th, x0:x0 + ln] = v
        elif t == 1:  # vertical line
            x = rng.next() % w; y0 = rng.next() % h; ln = rng.next() % h + 1
            th = 1 + rng.next() % 2; v = rng.next() % 80
            img[y0:y0 + ln, x:x + th] = v
        else:  # blob
            x0 = rng.next() % w; y0 = rng.next() % h
            bw = 1 + rng.next() % 12; bh = 1 + rng.next() % 12; v = rng.next() % 256
            img[y0:y0 + bh, x0:x0 + bw] = v
    return img


def arr(a):
    a = np.ascontiguousarray(a)
    return {"shape": list(a.shape), "dtype": "uint8",
            "zb64": base64.b64encode(zlib.compress(a.tobytes(), 9)).decode()}


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def canvas_size(h, w):
    ratio = 256.0 / 1280
    if h / w > ratio:
        return [int(w / h * 256), 256]
    return [1280, int(h / w * 1280)]


def generate(out_dir):
    repo = os.path.abspath(os.path.join(out_dir, '..', '..', '..'))
    r = random.Random(20240611)
    cases = []

    def add(kind, seed, sw, sh, dw, dh, tag):
        src = make_image(kind, seed, sw, sh)
        out = cv2.resize(src, (dw, dh))
        c = {"tag": tag, "kind": kind, "seed": seed, "sw": sw, "sh": sh, "dw": dw, "dh": dh,
             "srcSha": sha(src)[:16], "outSha": sha(out)}
        if dw * dh <= 40:
            c["out"] = arr(out)
        cases.append(c)

    def pick_kind(n):
        k = r.choice(['noise', 'scan', 'scan', 'ramp']) if n <= 150000 else r.choice(['scan', 'ramp'])
        return k

    seed = 1000

    def nxt():
        nonlocal seed
        seed += 1
        return seed

    # tiny / degenerate sizes
    for sw, sh, dw, dh in [(1, 1, 1, 1), (1, 1, 3, 3), (1, 5, 1, 2), (5, 1, 2, 1), (1, 7, 4, 7), (7, 1, 7, 5),
                           (2, 3, 4, 6), (2, 3, 1, 1), (3, 2, 5, 9), (2, 2, 1, 1), (4, 4, 2, 2), (1, 9, 1, 3),
                           (9, 1, 3, 1), (2, 3, 2, 3), (3, 3, 1, 1), (17, 1, 40, 1), (1, 40, 1, 17), (6, 6, 3, 6),
                           (6, 6, 6, 3), (5, 5, 10, 10), (8, 2, 4, 1)]:
        for kind in ('noise', 'scan'):
            add(kind, nxt(), sw, sh, dw, dh, 'tiny')
    # random small/medium
    for _ in range(165):
        sw = r.randint(1, 300); sh = r.randint(1, 300)
        mode = r.choice(['up', 'down', 'mix', 'wonly', 'honly', 'half', 'halfx', 'halfy', 'dbl', 'dblx', 'near'])
        if mode == 'up': dw, dh = int(sw * r.uniform(1.01, 5)) + 1, int(sh * r.uniform(1.01, 5)) + 1
        elif mode == 'down': dw, dh = max(1, int(sw * r.uniform(0.05, 0.99))), max(1, int(sh * r.uniform(0.05, 0.99)))
        elif mode == 'mix': dw, dh = max(1, int(sw * r.uniform(0.2, 3))), max(1, int(sh * r.uniform(0.2, 3)))
        elif mode == 'wonly': dw, dh = max(1, int(sw * r.uniform(0.2, 3))), sh
        elif mode == 'honly': dw, dh = sw, max(1, int(sh * r.uniform(0.2, 3)))
        elif mode == 'half': sw += sw % 2; sh += sh % 2; dw, dh = sw // 2, sh // 2
        elif mode == 'halfx': sw += sw % 2; dw, dh = sw // 2, max(1, int(sh * r.uniform(0.3, 1.8)))
        elif mode == 'halfy': sh += sh % 2; dw, dh = max(1, int(sw * r.uniform(0.3, 1.8))), sh // 2
        elif mode == 'dbl': dw, dh = sw * 2, sh * 2
        elif mode == 'dblx': dw, dh = sw * 2, sh
        else: dw, dh = sw + r.choice([-1, 1]), sh + r.choice([-1, 0, 1])
        dw = max(1, dw); dh = max(1, dh)
        add(pick_kind(sw * sh), nxt(), sw, sh, dw, dh, mode)
    # factors on mid-size images
    for f in [0.3, 0.37, 0.49, 0.5, 0.51, 0.62, 0.75, 0.9, 0.99, 1.0, 1.01, 1.1, 1.37, 1.5, 1.77, 2.0, 2.01, 2.5, 3.0, 3.3]:
        sw, sh = r.randint(60, 400), r.randint(60, 400)
        dw, dh = max(1, int(sw * f)), max(1, int(sh * f))
        add(pick_kind(sw * sh), nxt(), sw, sh, dw, dh, 'factor%g' % f)
    # large synthetic images
    for sw, sh, dw, dh in [(1920, 2400, 1600, 2083), (1900, 2400, 950, 1200), (1920, 1900, 1152, 1140),
                           (1920, 2500, 3840, 5000 // 1), (1000, 1200, 1990, 2397), (1920, 2200, 576, 660),
                           (1920, 2200, 1920, 1100), (1920, 2200, 960, 2200), (800, 900, 1600, 1800)]:
        add(r.choice(['scan', 'ramp']), nxt(), sw, sh, dw, dh, 'large')
    # homr size recipes on synthetic staff crops
    for _ in range(12):
        w = r.randint(600, 2000); h = r.randint(150, 400)
        cw, ch = canvas_size(h, w)
        add(r.choice(['scan', 'ramp', 'noise']), nxt(), w, h, cw, ch, 'staffcanvas')
        sf = ch / h
        add(r.choice(['scan', 'ramp']), nxt(), w, h, max(1, int(w * sf)), max(1, int(h * sf)), 'staffscale')

    # real pages
    pages = []
    for name in ('test1.png', 'test2.png'):
        g = cv2.cvtColor(cv2.imread(os.path.join(repo, 'Sheets', name), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)  # IMREAD_GRAYSCALE differs from cvtColor on these PNGs
        H, W = g.shape
        entry = {"file": name, "width": W, "height": H, "graySha": sha(g), "cases": []}
        for s in [0.3, 0.55, 0.8, 1.0, 1.25, 1.6, 2.0]:
            dw, dh = int(W * s), int(H * s)
            entry["cases"].append({"tag": "page%g" % s, "crop": None, "dw": dw, "dh": dh,
                                   "outSha": sha(cv2.resize(g, (dw, dh)))})
        for _ in range(3):
            w = r.randint(min(600, W // 2), min(2000, W)); h = r.randint(min(150, H // 2), min(400, H))
            x0 = r.randint(0, W - w); y0 = r.randint(0, H - h)
            crop = g[y0:y0 + h, x0:x0 + w]
            cw, ch = canvas_size(h, w)
            entry["cases"].append({"tag": "staffcanvas", "crop": [x0, y0, w, h], "dw": cw, "dh": ch,
                                   "outSha": sha(cv2.resize(crop, (cw, ch)))})
            sf = ch / h
            dw, dh = int(w * sf), int(h * sf)
            entry["cases"].append({"tag": "staffscale", "crop": [x0, y0, w, h], "dw": dw, "dh": dh,
                                   "outSha": sha(cv2.resize(crop, (dw, dh)))})
        pages.append(entry)

    with open(os.path.join(out_dir, 'resize.json'), 'w') as f:
        json.dump({"cv2": cv2.__version__, "cases": cases, "pages": pages}, f, separators=(',', ':'))


if __name__ == '__main__':
    generate(sys.argv[1])
'''

FIXTURE_GENERATORS['warpaffine'] = r'''
"""Fixture generator: cv2.getAffineTransform + cv2.warpAffine(INTER_LINEAR, BORDER_CONSTANT) uint8 1ch.
Writes warpaffine.json. Self-contained (cv2/numpy/stdlib)."""
import base64, hashlib, json, math, os, random, sys, zlib
import cv2
import numpy as np

MASK = 0xFFFFFFFF


class XS32:
    """xorshift32; identical implementation lives in tests/homr-staff-warpaffine.spec.ts"""

    def __init__(self, seed):
        self.x = (seed & MASK) or 1

    def next(self):
        x = self.x
        x ^= (x << 13) & MASK
        x ^= x >> 17
        x ^= (x << 5) & MASK
        self.x = x
        return x


def make_source(kind, seed, w, h):
    r = XS32(seed)
    a = np.zeros((h, w), dtype=np.uint8)
    if kind == "noise":
        for y in range(h):
            for x in range(w):
                a[y, x] = r.next() >> 24
    else:  # "scan": mostly 255 with dark lines + speckles
        for y in range(h):
            for x in range(w):
                n = r.next()
                v = 255
                if y % 9 < 2:
                    v = 30 + (n & 31)
                if x % 17 == 3:
                    v = 40
                if (n >> 8) % 50 == 0:
                    v = (n >> 16) & 255
                a[y, x] = v
    return a


def arr(a, dt):
    a = np.ascontiguousarray(a.astype(dt))
    return {"shape": list(a.shape), "dtype": np.dtype(dt).name,
            "zb64": base64.b64encode(zlib.compress(a.astype("<" + np.dtype(dt).str[1:]).tobytes(), 9)).decode()}


def bounding_rect_tri(t):
    return cv2.boundingRect(t.astype(np.float32).reshape(-1, 1, 2))


def gen_affine(rng):
    srcs, dsts = [], []

    def add(s, d):
        srcs.append(np.array(s, dtype=np.float32).reshape(3, 2))
        dsts.append(np.array(d, dtype=np.float32).reshape(3, 2))

    # 100 random integer triangles 0..2000 (dst independent random)
    for _ in range(100):
        add([rng.randint(0, 2000) for _ in range(6)], [rng.randint(0, 2000) for _ in range(6)])
    # 90 homr-like: dst = src + small integer y offsets
    for _ in range(90):
        s = [rng.randint(0, 2000) for _ in range(6)]
        d = list(s)
        for i in range(3):
            d[2 * i + 1] += rng.randint(-8, 8)
        add(s, d)
    # 100 cropped like warp_image
    for _ in range(100):
        x0, y0 = rng.randint(0, 2000), rng.randint(0, 2000)
        w = rng.randint(10, 300)
        s = np.array([[x0 + rng.randint(0, w), y0 + rng.randint(0, 60)] for _ in range(3)], dtype=np.float32)
        d = s.copy()
        for i in range(3):
            d[i, 1] += rng.randint(-8, 8)
            if rng.random() < 0.3:
                d[i, 0] += rng.randint(-3, 3)
        sr, dr = bounding_rect_tri(s), bounding_rect_tri(d)
        add(s - np.array([sr[0], sr[1]], dtype=np.float32), d - np.array([dr[0], dr[1]], dtype=np.float32))
    # singular / degenerate (collinear) cases: documents the partial-M behaviour
    for _ in range(12):
        x0, y0 = rng.randint(0, 100), rng.randint(0, 100)
        dx, dy = rng.randint(-5, 5), rng.randint(-5, 5)
        s = [x0, y0, x0 + dx, y0 + dy, x0 + 2 * dx, y0 + 2 * dy]
        add(s, [rng.randint(0, 100) for _ in range(6)])
    S = np.stack(srcs)
    D = np.stack(dsts)
    out = np.stack([cv2.getAffineTransform(S[i], D[i]) for i in range(len(S))]).reshape(-1, 6).astype(np.float64)
    return {"n": len(S), "src": arr(S.reshape(-1, 6), np.float32), "dst": arr(D.reshape(-1, 6), np.float32),
            "out": arr(out, np.float64)}


def warp_case(rng, kind, seed, w, h, M, dw, dh, bv, full_out_px=64):
    src = make_source(kind, seed, w, h)
    M = np.asarray(M, dtype=np.float64).reshape(2, 3)
    out = cv2.warpAffine(src, M, (dw, dh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bv)
    # compact: src=[kind,seed,w,h]; M kept as a raw float64 row (packed into one array by generate())
    c = {"src": [kind, seed, w, h], "_M": [float(v) for v in M.reshape(-1)], "dw": dw, "dh": dh, "bv": bv}
    if dw * dh <= full_out_px:
        c["out"] = arr(out, np.uint8)
    else:
        c["sha"] = hashlib.sha256(out.tobytes()).hexdigest()
    return c


def random_affine(rng, dw, dh, sw, sh):
    """forward matrix (src->dst) so that the dst window maps to somewhere around/over the src."""
    ang = rng.uniform(-math.pi, math.pi) if rng.random() < 0.5 else rng.uniform(-0.2, 0.2)
    sx, sy = rng.uniform(0.4, 2.5), rng.uniform(0.4, 2.5)
    sh_ = rng.uniform(-0.5, 0.5) if rng.random() < 0.4 else 0.0
    ca, sa = math.cos(ang), math.sin(ang)
    A = np.array([[ca * sx, -sa * sy + sh_], [sa * sx, ca * sy]])
    # translate so the src centre maps to dst centre +- jitter
    cs = np.array([sw / 2.0, sh / 2.0])
    cd = np.array([dw / 2.0 + rng.uniform(-dw, dw) * 0.7, dh / 2.0 + rng.uniform(-dh, dh) * 0.7])
    t = cd - A @ cs
    return np.concatenate([A, t[:, None]], axis=1)


# (seed, M) found by a search to distinguish FMA-contracted from plain scalar-tail interpolation (src 150x150 noise, dst 15x400)
TAIL_INTERP_CASES = [
    (661965562, [-0.2642499338268685, -1.7046497986889513, 47.588501148857176, 1.7046497986889513, -0.2642499338268685, 74.6841442771256]),
    (3251395755, [-1.3505524216394598, -0.488522326863042, 95.66328141838312, 0.488522326863042, -1.3505524216394598, 51.31597069092095]),
    (2399250497, [-0.19178193600637267, -1.3482851309970338, 56.29318729043007, 1.3482851309970338, -0.19178193600637267, 62.66627265140414]),
    (2808428213, [-0.28630392838836166, -0.9807976028859295, 51.522781983949244, 0.9807976028859295, -0.28630392838836166, 94.14112296886742]),
    (2825369333, [1.2920621082940316, -0.6180018323578058, 40.820284630171955, 0.6180018323578058, 1.2920621082940316, 67.03909573610872]),
    (1643913572, [-1.772496163945592, -0.4136019512748656, 41.81902112439275, 0.4136019512748656, -1.772496163945592, 86.94261534605175]),
    (3617222391, [-0.5015321639160534, -1.5825010206527061, 69.8531397106126, 1.5825010206527061, -0.5015321639160534, 54.52182429842651]),
    (164617470, [1.0633051648820333, -1.5506515522898043, 93.77993899397552, 1.5506515522898043, 1.0633051648820333, 79.63958817068487]),
    (2689389919, [0.9715418000704897, -1.6706903380355071, 59.536402421072125, 1.6706903380355071, 0.9715418000704897, 84.7630237461999]),
    (1500863926, [0.08251005850401573, -0.7332288458054945, 58.51521108765155, 0.7332288458054945, 0.08251005850401573, 59.10321105271578]),
    (2961021292, [-1.1435259806507139, -1.4304806958632739, 89.03644708450884, 1.4304806958632739, -1.1435259806507139, 65.19665923435241]),
    (2800178096, [-1.2308004185564332, -0.549175598522483, 59.82839310076088, 0.549175598522483, -1.2308004185564332, 64.71730021759868]),
]


def gen_warp(rng):
    cases = []
    widths = list(range(1, 41)) + [15, 16, 17, 31, 32, 33, 47, 48, 49]
    # A) homr-like: M from getAffineTransform of cropped triangle pairs
    for i in range(80):
        w = rng.randint(8, 120)
        th = rng.randint(6, 60)
        s = np.array([[rng.randint(0, w - 1), rng.randint(0, th - 1)] for _ in range(3)], dtype=np.float32)
        d = s.copy()
        for k in range(3):
            d[k, 1] += rng.randint(-6, 6)
        sr, dr = bounding_rect_tri(s), bounding_rect_tri(d)
        if sr[2] <= 0 or sr[3] <= 0 or dr[2] <= 0 or dr[3] <= 0:
            continue
        sc = s - np.array([sr[0], sr[1]], dtype=np.float32)
        dc = d - np.array([dr[0], dr[1]], dtype=np.float32)
        M = cv2.getAffineTransform(sc, dc)
        if not np.all(np.isfinite(M)):
            continue
        kind = "scan" if i % 2 else "noise"
        cases.append(warp_case(rng, kind, rng.randint(1, 2**32 - 1), sr[2], sr[3], M, dr[2], dr[3], 1))
    # B) random affines, src 1x1..300x300, dst widths incl. tail-exercising ones
    for i in range(150):
        dw = rng.choice(widths)
        dh = rng.randint(1, 6)
        big = rng.random() < 0.15
        if big:
            dw, dh = rng.randint(40, 90), rng.randint(20, 70)
        sw = rng.choice([1, 2, 3, rng.randint(1, 40), rng.randint(1, 300), rng.randint(100, 300)])
        sh = rng.choice([1, 2, 3, rng.randint(1, 40), rng.randint(1, 300), rng.randint(100, 300)])
        M = random_affine(rng, dw, dh, sw, sh)
        kind = rng.choice(["noise", "scan"])
        bv = rng.choice([0, 1, 255, 1, 7])
        cases.append(warp_case(rng, kind, rng.randint(1, 2**32 - 1), sw, sh, M, dw, dh, bv))
    # C) near-identity / integer translations / half-pixel shifts (rounding-tie stress)
    for i in range(40):
        sw, sh = rng.randint(20, 120), rng.randint(5, 40)
        dw, dh = rng.choice([16, 17, 32, 33, 48, 49, 31, 15]), rng.randint(2, 8)
        tx = rng.choice([0.0, 0.5, 0.25, -0.5, 1.0, rng.uniform(-3, 3)])
        ty = rng.choice([0.0, 0.5, 0.25, -0.5, -3.0, rng.uniform(-3, 3)])
        sxs = rng.choice([1.0, 1.0, 1.0, 0.5, 2.0, 1.0001])
        M = np.array([[sxs, 0, tx], [0, 1.0, ty]])
        kind = rng.choice(["noise", "scan"])
        cases.append(warp_case(rng, kind, rng.randint(1, 2**32 - 1), sw, sh, M, dw, dh, rng.choice([1, 0, 255])))
    # D) rounding stress: many scalar-tail pixels (narrow dst) and many vector pixels, hash only
    for i in range(30):
        dw = rng.choice([1, 3, 7, 8, 13, 15, 16, 17, 31, 33, 40])
        dh = rng.randint(100, 250)
        sw, sh = rng.randint(30, 200), rng.randint(30, 200)
        M = random_affine(rng, dw, dh, sw, sh)
        M[:, :2] = M[:, :2] * rng.choice([1.0, 0.37, 0.8])
        cases.append(warp_case(rng, "noise", rng.randint(1, 2**32 - 1), sw, sh, M, dw, dh, rng.choice([1, 0, 255])))
    # E) adversarial: scalar-tail interpolation FMA-vs-plain discriminators
    for seed, M in TAIL_INTERP_CASES:
        cases.append(warp_case(rng, "noise", seed, 150, 150, M, 15, 400, 1))
    return cases


def generate(out_dir):
    rng = random.Random(20260713)
    warp = gen_warp(rng)
    Mall = np.array([c.pop("_M") for c in warp], dtype=np.float64)
    data = {"affine": gen_affine(rng), "warpM": arr(Mall, np.float64), "warp": warp}
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "warpaffine.json")
    with open(p, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(p, os.path.getsize(p), "bytes;", data["affine"]["n"], "affine,", len(data["warp"]), "warp")


if __name__ == "__main__":
    generate(sys.argv[1])
'''

FIXTURE_GENERATORS['subdiv2d'] = r'''
"""Fixture generator for cvDelaunayTriangleList (cv2.Subdiv2D). Self-contained (cv2/numpy/stdlib).

Each case: rect [x,y,w,h], points (float32 flat), tri (uint8 point indices, 3 per triangle, in cv2's
triangle order; expanding them through the points reproduces cv2's float32 output byte for byte --
asserted here), sha (sha256 of the raw cv2 getTriangleList() float32 bytes).
"""
import base64
import hashlib
import json
import os
import sys
import zlib

import cv2
import numpy as np


def arr(a, dtype):
    a = np.ascontiguousarray(np.asarray(a).astype(dtype))
    return {
        "shape": list(a.shape),
        "dtype": np.dtype(dtype).name,
        "zb64": base64.b64encode(zlib.compress(a.astype("<" + np.dtype(dtype).str[1:]).tobytes(), 9)).decode(),
    }


def homr_rect(pts):
    r = cv2.boundingRect(np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2))
    return (r[0] - 10, r[1] - 10, r[2] + 20, r[3] + 20)


def run_cv(rect, pts):
    sd = cv2.Subdiv2D(tuple(int(v) for v in rect))
    for p in pts:
        sd.insert((float(p[0]), float(p[1])))
    return np.asarray(sd.getTriangleList(), dtype=np.float32).reshape(-1, 6)


def make_case(kind, rect, pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    assert len(pts) < 256
    tri = run_cv(rect, pts)
    index = {}
    for i, p in enumerate(pts):
        index.setdefault((float(p[0]), float(p[1])), i)
    idx = []
    for t in tri:
        for k in range(3):
            idx.append(index[(float(t[2 * k]), float(t[2 * k + 1]))])
    idx = np.array(idx, dtype=np.uint8)
    back = pts[idx.astype(int)].reshape(-1, 6) if len(idx) else np.zeros((0, 6), np.float32)
    assert back.tobytes() == tri.tobytes(), "index expansion not exact"
    integral = bool(np.all(pts == np.round(pts)) and np.abs(pts).max() < 32000)
    out = {
        "kind": kind,
        "rect": [int(v) for v in rect],
        # integral points: planar int16 LE deltas [dx..., dy...] carried as a uint8 array; else float32
        "points": arr(np.concatenate([np.diff(pts[:, 0].astype(np.int64), prepend=0), np.diff(pts[:, 1].astype(np.int64), prepend=0)]).astype("<i2").view(np.uint8), np.uint8) if integral else arr(pts.reshape(-1), np.float32),
        "int16": integral,
        "sha": hashlib.sha256(tri.tobytes()).hexdigest()[:32],
    }
    # full (index) triangle list only for small cases (fixture size budget); sha covers every case
    if len(pts) <= 30:
        out["tri"] = arr(idx, np.uint8)
    return out


def homr_points(rng, W, H, nlines_hint, jitter, flat):
    """Mirror calculate_span_and_optimal_points + calculate_dewarp_transformation (src or dst set)."""
    step = max(1, int(H / 6))
    # shared y delta per x, like homr (depends on staff position at x only)
    phase = rng.uniform(0, 6.28)
    wl = rng.uniform(200, 1500)
    delta = {}
    first = True
    for x in range(2, W, 80):
        d = 0 if first else int(round(jitter * np.sin(x / wl * 6.28 + phase) + rng.integers(-1, 2) * (jitter > 0)))
        first = False
        delta[x] = d
    span, opt = [], []
    for y in range(2, H - 2, step):
        line = []
        for x in range(2, W, 80):
            p = (x, y + delta[x])
            if 0 <= p[0] < W and 0 <= p[1] < H:
                line.append(p)
        if len(line) > 2:
            span.append(line)
            avg = sum(p[1] for p in line) / len(line)
            opt.append([(p[0], int(avg)) for p in line])
    lines = opt if flat else span
    if not lines:
        return None
    lines = lines[: max(1, nlines_hint)] if nlines_hint else lines
    lines = [list(l) for l in lines]
    for l in lines:
        l.insert(0, (0, l[0][1]))
        l.append((W, l[-1][1]))
    lines.insert(0, [(0, 0), (W, 0)])
    lines.append([(0, H), (W, H)])
    return np.concatenate([np.array(l, dtype=np.float32) for l in lines])


def generate(out_dir):
    rng = np.random.default_rng(20250211)
    cases = []
    # (a) homr-like
    n_a = 0
    while n_a < 100:
        W = int(rng.integers(300, 2001))
        H = int(rng.integers(150, 401))
        nl = int(rng.integers(1, 7))
        flat = n_a % 3 == 2
        jitter = [0, 1, 2, 3, 4][int(rng.integers(0, 5))]
        pts = homr_points(rng, W, H, nl, jitter, flat)
        if pts is None or len(pts) < 3 or len(pts) > 250:
            continue
        cases.append(make_case("homr_flat" if flat else "homr_src", homr_rect(pts), pts))
        n_a += 1
    # (b) random integer sets, some duplicates
    for k in range(48):
        n = int(min(200, round(np.exp(rng.uniform(np.log(3), np.log(200))))))
        span = int(rng.choice([8, 20, 60, 300, 1000]))  # small spans force duplicates
        ox, oy = int(rng.integers(-50, 50)), int(rng.integers(-50, 50))
        pts = np.stack([rng.integers(0, span, n), rng.integers(0, span, n)], 1) + [ox, oy]
        if k % 3 == 0 and n > 6:
            d = int(rng.integers(1, n // 3 + 1))
            pts[rng.integers(0, n, d)] = pts[rng.integers(0, n, d)]
        cases.append(make_case("random_int", homr_rect(pts), pts))
    # (c) grids, collinear, border points
    for k in range(60):
        t = k % 6
        if t == 0:  # regular grid (cocircular)
            gx, gy = int(rng.integers(2, 12)), int(rng.integers(2, 12))
            sx, sy = int(rng.integers(1, 40)), int(rng.integers(1, 40))
            pts = [(2 + i * sx, 2 + j * sy) for j in range(gy) for i in range(gx)]
            kind = "grid"
        elif t == 1:  # square grid, shuffled insertion order
            g = int(rng.integers(3, 12))
            s = int(rng.integers(1, 30))
            pts = [(i * s, j * s) for j in range(g) for i in range(g)]
            rng.shuffle(pts)
            kind = "grid_shuffled"
        elif t == 2:  # collinear
            n = int(rng.integers(3, 40))
            dx, dy = [(1, 0), (0, 1), (1, 1), (2, 1), (1, -1)][int(rng.integers(0, 5))]
            s = int(rng.integers(1, 20))
            pts = [(10 + i * s * dx, 100 + i * s * dy) for i in range(n)]
            if rng.integers(0, 2):
                rng.shuffle(pts)
            kind = "collinear"
        elif t == 3:  # collinear lines plus 1-2 off-line points
            n = int(rng.integers(3, 30))
            pts = [(5 + i * 7, 50) for i in range(n)] + [(int(rng.integers(0, 100)), int(rng.integers(0, 100)))]
            kind = "collinear_plus"
        elif t == 4:  # points on the rect border (rect given explicitly, points at x==rx and x==rx+w-1)
            rx, ry = int(rng.integers(-20, 20)), int(rng.integers(-20, 20))
            w, h = int(rng.integers(10, 200)), int(rng.integers(10, 200))
            pts = [(rx, ry), (rx + w - 1, ry), (rx, ry + h - 1), (rx + w - 1, ry + h - 1)]
            for _ in range(int(rng.integers(0, 25))):
                side = int(rng.integers(0, 4))
                a = int(rng.integers(0, w if side < 2 else h))
                pts.append([(rx + a, ry), (rx + a, ry + h - 1), (rx, ry + a), (rx + w - 1, ry + a)][side])
            rect = (rx, ry, w, h)
            cases.append(make_case("border", rect, pts))
            continue
        else:  # cocircular: points on a circle of radius 5/10/25 (integer pythagorean lattice)
            r = int(rng.choice([5, 10, 25, 65]))
            cand = [(x, y) for x in range(-r, r + 1) for y in range(-r, r + 1) if x * x + y * y == r * r]
            pts = [(100 + x, 100 + y) for x, y in cand]
            rng.shuffle(pts)
            kind = "cocircular"
        cases.append(make_case(kind, homr_rect(pts), pts))
    # (d) non-integer float32 points
    for k in range(10):
        n = int(rng.integers(3, 60))
        pts = rng.uniform(0, 100, (n, 2)).astype(np.float32)
        if k % 2:
            pts = (np.round(pts * 4) / 4).astype(np.float32)
        cases.append(make_case("float", (-10, -10, 120, 120), pts))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "subdiv2d.json"), "w") as f:
        json.dump({"cv2": cv2.__version__, "cases": cases}, f, separators=(",", ":"))


if __name__ == "__main__":
    generate(sys.argv[1])
'''

FIXTURE_GENERATORS['fillpoly'] = r'''
"""Fixture generator: cv2.fillConvexPoly(mask, pts, 255) default LINE_8 / shift 0."""
import base64, json, os, sys, zlib
import cv2
import numpy as np


def arr(a, dtype):
    a = np.ascontiguousarray(a.astype(dtype))
    return {"shape": list(a.shape), "dtype": np.dtype(dtype).name,
            "zb64": base64.b64encode(zlib.compress(a.astype('<' + np.dtype(dtype).str[1:]).tobytes(), 9)).decode()}


def generate(out_dir: str) -> None:
    rng = np.random.RandomState(20240611)
    cases = []
    masks = []

    def add(w, h, pts, value=255, init=0):
        img = np.full((h, w), init, np.uint8)
        p = np.array(pts, np.int32).reshape(-1, 2)
        cv2.fillConvexPoly(img, p, value)
        cases.append({"w": w, "h": h, "pts": [int(v) for v in p.reshape(-1)], "value": value, "init": init})
        masks.append(img.reshape(-1))

    # homr-like: triangle vertices offset to own bbox, w = max-min+1
    for k in range(160):
        big = k % 5 == 0
        mx = 200 if big else 40
        my = 120 if big else 30
        t = rng.randint(0, [mx, my], size=(3, 2))
        if k % 7 == 0:  # thin / flat
            t[:, 1] = t[0, 1] + rng.randint(-1, 2, size=3)
        if k % 11 == 0:  # collinear
            a = rng.randint(0, [mx, my], size=2)
            d = rng.randint(-5, 6, size=2)
            t = np.array([a + d * i for i in (0, 1, 3)])
            t = np.clip(t, 0, None)
        t = t - t.min(axis=0)
        w, h = int(t[:, 0].max() + 1), int(t[:, 1].max() + 1)
        add(w, h, t)
    # random triangles / convex quads partly outside
    for k in range(90):
        w, h = int(rng.randint(1, 60)), int(rng.randint(1, 40))
        n = 3 if k % 2 == 0 else 4
        if n == 3:
            pts = rng.randint(-30, 90, size=(3, 2))
        else:
            c = rng.randint(-10, 70, size=2)
            r = rng.randint(2, 40)
            ang = np.sort(rng.uniform(0, 2 * np.pi, 4))
            pts = np.stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)], 1).round().astype(int)
        add(w, h, pts, value=int(rng.randint(1, 256)), init=int(rng.randint(0, 2)) * 7)
    # single points, duplicates, two points, far outside
    for k in range(30):
        w, h = int(rng.randint(1, 20)), int(rng.randint(1, 20))
        kind = k % 6
        p = rng.randint(-5, 25, size=(3, 2))
        if kind == 0: pts = p[:1]
        elif kind == 1: pts = np.array([p[0], p[0], p[0]])
        elif kind == 2: pts = p[:2]
        elif kind == 3: pts = np.array([p[0], p[1], p[1]])
        elif kind == 4: pts = np.array([p[0], p[1], p[0], p[1]])
        else: pts = rng.randint(-1000, 1000, size=(3, 2))
        add(w, h, pts)
    # exact corners / full-border triangles
    for w, h in [(1, 1), (2, 2), (5, 3), (200, 120), (1, 50), (50, 1), (17, 17)]:
        add(w, h, [(0, 0), (w - 1, 0), (0, h - 1)])
        add(w, h, [(0, h - 1), (w - 1, 0), (w - 1, h - 1)])
        add(w, h, [(0, 0), (w - 1, h - 1), (w - 1, 0)])
        add(w, h, [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)])
    flat = np.concatenate(masks)
    with open(os.path.join(out_dir, "fillpoly.json"), "w") as f:
        json.dump({"cases": cases, "masks": arr(flat, np.uint8)}, f, separators=(",", ":"))


if __name__ == "__main__":
    generate(sys.argv[1])
'''

FIXTURE_GENERATORS['contours'] = r'''
"""Fixture generator: cv2.findContours(RETR_TREE, CHAIN_APPROX_SIMPLE) bounding-rect multisets."""
import base64, hashlib, json, os, sys, zlib
import cv2
import numpy as np

SHEETS = os.environ.get("BEATSCRIBE_SHEETS", r"C:\Dev\Music\Sheets")


def arr(a, dtype):
    a = np.ascontiguousarray(a.astype(dtype))
    return {"shape": list(a.shape), "dtype": np.dtype(dtype).name,
            "zb64": base64.b64encode(zlib.compress(a.astype('<' + np.dtype(dtype).str[1:]).tobytes(), 9)).decode()}


def rects(img):
    cs, _ = cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    r = [cv2.boundingRect(c) for c in cs]
    r.sort(key=lambda t: (t[1], t[0], t[2], t[3]))
    return r


def generate(out_dir: str) -> None:
    rng = np.random.RandomState(777)
    imgs = []

    def add(img, name):
        imgs.append((name, (img != 0).astype(np.uint8) * 255))

    # noise
    for k in range(60):
        dens = 0.05 + 0.9 * (k / 59.0)
        w, h = int(rng.randint(1, 50)), int(rng.randint(1, 50))
        add((rng.rand(h, w) < dens).astype(np.uint8), "noise")
    for k in range(3):
        w, h = int(rng.randint(60, 110)), int(rng.randint(60, 110))
        add((rng.rand(h, w) < 0.05 + 0.1 * k / 2).astype(np.uint8), "noise-big")
    # tiny exhaustive
    for w, h in [(1, 1), (1, 2), (2, 1), (2, 2), (3, 3)]:
        for m in range(1 << (w * h)):
            if w * h <= 4 or m % 7 == 0:
                add(np.array([(m >> i) & 1 for i in range(w * h)], np.uint8).reshape(h, w), "tiny")
    add(np.zeros((9, 11), np.uint8), "zeros")
    add(np.ones((9, 11), np.uint8), "ones")
    add(np.ones((1, 1), np.uint8), "one")
    add(np.ones((100, 150), np.uint8), "ones-big")
    add(np.zeros((100, 150), np.uint8), "zeros-big")
    yy, xx = np.mgrid[0:12, 0:15]
    add(((xx + yy) % 2).astype(np.uint8), "checker")
    add(((xx + yy + 1) % 2).astype(np.uint8), "checker2")
    add(((xx % 2 == 0) & (yy % 2 == 0)).astype(np.uint8), "dots")
    # blobs, rings, nested rings, lines, borders
    for k in range(40):
        h, w = int(rng.randint(10, 120)), int(rng.randint(10, 160))
        im = np.zeros((h, w), np.uint8)
        kind = k % 8
        for _ in range(int(rng.randint(1, 6))):
            cx, cy = int(rng.randint(-5, w + 5)), int(rng.randint(-5, h + 5))
            if kind == 0:
                cv2.circle(im, (cx, cy), int(rng.randint(1, 30)), 1, -1)
            elif kind == 1:
                cv2.circle(im, (cx, cy), int(rng.randint(2, 30)), 1, int(rng.randint(1, 4)))
            elif kind == 2:
                for r in range(int(rng.randint(3, 40)), 1, -int(rng.randint(2, 6))):
                    cv2.circle(im, (cx, cy), r, 1 if (r // 2) % 2 else 0, 1 if rng.rand() < .5 else 2)
            elif kind == 3:
                cv2.line(im, (cx, cy), (int(rng.randint(-5, w + 5)), int(rng.randint(-5, h + 5))), 1, 1)
            elif kind == 4:
                cv2.rectangle(im, (cx, cy), (cx + int(rng.randint(1, 40)), cy + int(rng.randint(1, 40))), 1, int(rng.randint(1, 3)))
            elif kind == 5:
                cv2.ellipse(im, (cx, cy), (int(rng.randint(1, 30)), int(rng.randint(1, 15))), int(rng.randint(0, 180)), 0, 360, 1, -1)
            elif kind == 6:  # diagonal-touching holes
                for i in range(0, min(h, w) - 2, 2):
                    im[i:i + 2, i:i + 2] = 1
                im[0, :] = 1; im[:, w - 1] = 1
            else:
                cv2.fillPoly(im, [rng.randint(-5, max(w, h), size=(int(rng.randint(3, 7)), 2)).astype(np.int32)], 1)
        add(im, "shape%d" % kind)
    for k in range(10):  # filled borders / frames
        h, w = int(rng.randint(5, 80)), int(rng.randint(5, 80))
        im = np.zeros((h, w), np.uint8)
        t = int(rng.randint(1, 4))
        s = k % 5
        if s == 0: im[:t] = 1
        elif s == 1: im[:, -t:] = 1
        elif s == 2: im[:t] = 1; im[-t:] = 1; im[:, :t] = 1; im[:, -t:] = 1
        elif s == 3: im[:] = 1; im[t:-t, t:-t] = 0
        else: im[:] = 1; im[t:-t, t:-t] = 0; im[2 * t:-2 * t, 2 * t:-2 * t] = 1
        add(im, "frame")
    # pixel-only crops shaped like homr (staff-like lines + blobs)
    for k in range(25):
        h, w = int(rng.randint(30, 100)), int(rng.randint(60, 200))
        im = np.zeros((h, w), np.uint8)
        for y in range(int(rng.randint(3, 10)), h, int(rng.randint(8, 14))):
            im[y, :] = 1
        for _ in range(int(rng.randint(2, 10))):
            cv2.ellipse(im, (int(rng.randint(0, w)), int(rng.randint(0, h))), (int(rng.randint(2, 8)), int(rng.randint(2, 6))), int(rng.randint(0, 180)), 0, 360, 1, -1)
        add(im, "stafflike")

    realistic = []
    for fname, boxes in [("test1.png", [(0, 0, 300, 120), (100, 150, 492, 260), (0, 450, 400, 596), (100, 300, 340, 420)]),
                         ("test2.png", [(0, 0, 300, 120), (300, 400, 500, 480), (0, 200, 300, 320), (0, 400, 1300, 520)])]:
        g = cv2.imread(os.path.join(SHEETS, fname), cv2.IMREAD_GRAYSCALE)
        for (x0, y0, x1, y1) in boxes:
            crop = g[y0:y1, x0:x1].copy()
            _, th = cv2.threshold(crop, 97, 255, cv2.THRESH_BINARY)
            th = 255 - th
            realistic.append((fname + str((x0, y0, x1, y1)), th))
    allimgs = imgs + realistic

    shapes, bits, rect_counts, rect_vals, names, rect_hash = [], [], [], [], [], []
    for name, im in allimgs:
        shapes.append([int(im.shape[0]), int(im.shape[1])])
        bits.append(np.packbits((im != 0).reshape(-1)))
        r = rects(im)
        rect_hash.append(hashlib.sha256(np.array(r, np.int32).astype('<i4').tobytes()).hexdigest()[:16])
        if len(r) <= 40:
            rect_counts.append(len(r))
            rect_vals.extend(v for t in r for v in t)
        else:
            rect_counts.append(-len(r))  # negative: only the count + sha256 are stored
        names.append(name)
    out = {
        "names": names,
        "shapes": shapes,
        "bitLens": [int(b.size) for b in bits],
        "bits": arr(np.concatenate(bits), np.uint8),
        "rectCounts": rect_counts,
        "rectSha256": rect_hash,
        "rects": arr(np.array(rect_vals, np.int32), np.int32),
        "realisticFrom": len(imgs),
    }
    with open(os.path.join(out_dir, "contours.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))


if __name__ == "__main__":
    generate(sys.argv[1])
'''

FIXTURE_GENERATORS['glue'] = r'''
"""Fixture generator for the stage-(c) glue (numpy math, Staff model, regions, image utils, dewarp, prepare).

May import homr read-only. Pseudo-random inputs come from a mulberry32 PRNG replicated in the TS spec
(only expected outputs are stored); the synthetic page and the ensure/region specs are stored literally.
"""
import base64
import hashlib
import json
import math
import os
import random
import sys
import zlib

import cv2
import numpy as np

from homr.debug import Debug
from homr.image_utils import crop_image_and_return_new_top
from homr.model import MultiStaff, Staff, StaffPoint
from homr.staff_dewarping import calculate_span_and_optimal_points, dewarp_staff_image
from homr.staff_parsing import (
    _calculate_region,
    _dewarp_staff,
    _ensure_same_number_of_staffs,
    get_tr_omr_canvas_size,
    prepare_staff_image,
    remove_black_contours_at_edges_of_image,
)
from homr.staff_regions import StaffRegions

M = 0xFFFFFFFF


def imul(a, b):
    return (a * b) & M


class Mulberry32:
    def __init__(self, seed):
        self.a = seed & M

    def next(self):
        self.a = (self.a + 0x6D2B79F5) & M
        t = self.a
        t = imul(t ^ (t >> 15), t | 1)
        t = (t ^ ((t + imul(t ^ (t >> 7), t | 61)) & M)) & M
        return (t ^ (t >> 14)) & M

    def u53(self):
        a = self.next() >> 5
        b = self.next() >> 6
        return (a * 67108864 + b) / 9007199254740992.0

    def uniform(self, lo, hi):
        return lo + (hi - lo) * self.u53()


def arr(a, dtype):
    a = np.ascontiguousarray(np.asarray(a).astype(dtype))
    return {
        "shape": list(a.shape),
        "dtype": np.dtype(dtype).name,
        "zb64": base64.b64encode(zlib.compress(a.astype("<" + np.dtype(dtype).str[1:]).tobytes(), 9)).decode(),
    }


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------- numpy math
POW10 = {e: float("1e%d" % e) for e in range(-8, 9)}


def gen_array(rng, k):
    n = 1 + rng.next() % 300
    if k % 5 == 0:
        v = rng.u53() * POW10[(rng.next() % 17) - 8]
        if rng.next() & 1:
            v = -v
        return [v] * n
    out = []
    for _ in range(n):
        if k % 7 == 0:
            out.append(float(rng.next() % 1000) / 2.0)
        else:
            m = rng.u53()
            e = (rng.next() % 17) - 8
            neg = rng.next() & 1
            v = m * POW10[e]
            out.append(-v if neg else v)
    return out


def gen_numpy():
    rng = Mulberry32(12345)
    count = 420
    sums, means, meds = [], [], []
    for k in range(count):
        a = np.array(gen_array(rng, k), dtype=np.float64)
        sums.append(float(np.add.reduce(a)))
        means.append(float(np.mean(a)))
        meds.append(float(np.median(a)))
    return {"seed": 12345, "count": count, "sum": arr(sums, np.float64), "mean": arr(means, np.float64),
            "median": arr(meds, np.float64)}


# ---------------------------------------------------------------- staff model
def gen_staff(rng, ylo, yhi, intx=False, zero2=False):
    n = 3 + rng.next() % 8
    if intx:
        x0 = rng.next() % 60
        step = 8 + rng.next() % 38
    else:
        x0 = rng.uniform(0, 60)
        step = rng.uniform(8, 45)
    nl = 10 if rng.next() % 4 == 0 else 5
    base = rng.uniform(ylo, yhi)
    u = rng.uniform(6, 24)
    xs = [x0 + i * step for i in range(n)]
    ys = []
    for _ in range(n):
        drift = rng.uniform(-6, 6)
        ys.append([base + k * u + drift + rng.uniform(-0.5, 0.5) for k in range(nl)])
    if zero2:
        shift = ys[0][2]
        ys = [[y - shift for y in row] for row in ys]
    return xs, ys


def mk_staff(xs, ys, grand=False):
    s = Staff([StaffPoint(x, list(y), 0.0) for x, y in zip(xs, ys)])
    s.is_grandstaff = grand
    return s


def summary(s):
    return [float(s.min_x), float(s.max_x), float(s.min_y), float(s.max_y), float(s.average_unit_size)]


def gen_staff_cases():
    rng = Mulberry32(777)
    cases = []
    for c in range(8):
        xs, ys = gen_staff(rng, 30, 1500, intx=(c % 3 == 0))
        grand = bool(rng.next() & 1)
        off = (rng.uniform(0, 300), rng.uniform(0, 500))
        sc = rng.uniform(0.2, 3.0)
        qs = [rng.uniform(-80, xs[-1] + 80) for _ in range(6)]
        qs += [(xs[i] + xs[i + 1]) / 2 for i in range(min(3, len(xs) - 1))]
        s = mk_staff(xs, ys, grand)
        t = _dewarp_staff(s, None, np.array(off, dtype=np.float64), sc)
        get_at = []
        for q in qs:
            p = s.get_at(q)
            get_at.append(-1 if p is None else [id(g) for g in s.grid].index(id(p)))
        cases.append({
            "unit": arr([p.average_unit_size for p in s.grid], np.float64),
            "summary": arr(summary(s), np.float64),
            "getAt": get_at,
            "tx": arr([p.x for p in t.grid], np.float64),
            "ty": arr([v for p in t.grid for v in p.y], np.float64),
            "tsummary": arr(summary(t), np.float64),
            "tgrand": bool(t.is_grandstaff),
        })
    return {"seed": 777, "cases": cases}


# ---------------------------------------------------------------- ensure / regions
def gen_ensure():
    rnd = random.Random(99)
    want = {"same": 5, "dropFirst": 8, "dropLast": 8, "breakApart": 10}
    got = {k: 0 for k in want}
    cases = []
    tries = 0
    while any(got[k] < want[k] for k in want) and tries < 20000:
        tries += 1
        H = rnd.choice([200, 500, 800])
        S = rnd.randint(1, 6)
        nstaff = rnd.choice([1, 2])
        counts = [nstaff] * S
        for _ in range(rnd.choice([0, 1, 1, 2])):
            counts[rnd.randrange(S)] = rnd.choice([1, 2, 3])
        systems = []
        y = rnd.choice([0, 20, 60])
        for c in counts:
            staffs = []
            for _ in range(c):
                staffs.append([rnd.choice([0, 10, 40, 60, 120, 300]), H - rnd.choice([0, 10, 40, 60, 100, 300]),
                               y + (rnd.choice([0, 0, 30, 70, 120]))])
                y += rnd.choice([0, 20, 60])
            staffs.sort(key=lambda s: s[2])
            systems.append(staffs)
            y += rnd.choice([30, 90, 150])
        objs = [[mk_staff([s[0], s[1]], [[s[2] + 10 * k for k in range(5)]] * 2) for s in sysm] for sysm in systems]
        multis = [MultiStaff(list(o), []) for o in objs]
        img = np.zeros((H, 10), np.uint8)
        res = _ensure_same_number_of_staffs(multis, img)
        if res is multis:
            branch = "same"
        elif len(res) == len(multis) - 1 and res[0] is multis[1]:
            branch = "dropFirst"
        elif len(res) == len(multis) - 1 and res[0] is multis[0]:
            branch = "dropLast"
        else:
            branch = "breakApart"
        if got[branch] >= want[branch]:
            continue
        got[branch] += 1
        ident = {}
        for si, o in enumerate(multis):
            for ti, s in enumerate(o.staffs):
                ident[id(s)] = [si, ti]
        order = [[ident[id(s)] for s in ms.staffs] for ms in res]
        cases.append({"H": H, "systems": systems, "branch": branch, "order": order})
    return {"cases": cases, "counts": got}


def gen_regions():
    rnd = random.Random(4242)
    cases = []
    for c in range(6):
        multis_spec = []
        y = rnd.uniform(10, 80)
        for _ in range(rnd.randint(2, 4)):
            m = []
            for _ in range(rnd.choice([1, 1, 2])):
                u = rnd.uniform(6, 20)
                xs = [rnd.uniform(0, 100) + 60 * i for i in range(rnd.randint(2, 4))]
                m.append({"xs": xs, "base": y, "u": u})
                y += 4 * u + rnd.choice([-30, 0, 20, 60, 140])
            multis_spec.append(m)
            y += rnd.uniform(0, 120)
        multis = []
        for m in multis_spec:
            staffs = [mk_staff(s["xs"], [[s["base"] + k * s["u"] for k in range(5)]] * len(s["xs"])) for s in m]
            multis.append(MultiStaff(staffs, []))
        regs = StaffRegions(multis)
        order = [[ms_i, st_i] for ms_i, ms in enumerate(multis) for st_i in range(len(ms.staffs))]
        regions = [[float(v) for v in _calculate_region(multis[ms_i].staffs[st_i], regs)] for ms_i, st_i in order]
        ys = [rnd.uniform(-20, y + 100) for _ in range(8)] + [regs.centers[0][0], regs.centers[-1][1]]
        above = [float(regs.get_start_of_closest_staff_above(v)) for v in ys]
        below = [float(regs.get_start_of_closest_staff_below(v)) for v in ys]
        cases.append({"multis": multis_spec, "regions": regions, "centers": [list(map(float, c)) for c in regs.centers],
                      "ys": ys, "above": above, "below": below})
    return {"cases": cases}


# ---------------------------------------------------------------- canvas size
def gen_canvas():
    rng = Mulberry32(2024)
    out = []
    for k in range(400):
        if k < 120:
            h = 1 + rng.next() % 1500
            w = 5 * h + (rng.next() % 5) - 2
        else:
            h = 1 + rng.next() % 3000
            w = 1 + rng.next() % 6000
        w = max(w, 1)
        r = get_tr_omr_canvas_size((h, w))
        out += [int(r[0]), int(r[1])]
    return {"seed": 2024, "count": 400, "out": arr(out, np.int32)}


# ---------------------------------------------------------------- span / optimal
def enc_lines(lines):
    out = [len(lines)]
    for line in lines:
        out.append(len(line))
        for p in line:
            out += [int(p[0]), int(p[1])]
    return out


def gen_span():
    rng = Mulberry32(31337)
    cases = []
    for c in range(24):
        H = 30 + rng.next() % 570
        W = 100 + rng.next() % 1100
        if c == 3:
            H = 11
        xs, ys = gen_staff(rng, -20, H + 20, intx=(c % 4 == 1), zero2=(c % 3 == 0))
        s = mk_staff(xs, ys)
        sp, op = calculate_span_and_optimal_points(s, np.zeros((H, W), np.uint8))
        cases.append({"W": W, "H": H, "span": arr(enc_lines(sp), np.int32), "opt": arr(enc_lines(op), np.int32)})
    return {"seed": 31337, "cases": cases}


# ---------------------------------------------------------------- crop
def gen_crop():
    rng = Mulberry32(555)
    cases = []
    for c in range(60):
        w = 3 + rng.next() % 38
        h = 3 + rng.next() % 38
        img = np.array([rng.next() & 255 for _ in range(w * h)], np.uint8).reshape(h, w)
        co = []
        for _ in range(4):
            if rng.next() % 3 == 0:
                co.append(rng.uniform(-40, 80))
            else:
                co.append((rng.next() % 241) / 2 - 40)
        crop, tl = crop_image_and_return_new_top(img, *co)
        cases.append({"shape": [int(crop.shape[0]), int(crop.shape[1])], "tl": [int(tl[0]), int(tl[1])],
                      "sha": sha(crop)})
    return {"seed": 555, "cases": cases}


# ---------------------------------------------------------------- black contours
def gen_black_img(rng, w, h):
    img = np.full((h, w), 255, np.uint8)
    for _ in range(6):
        x = rng.next() % w
        y = rng.next() % h
        rw = 1 + rng.next() % (w // 2)
        rh = 1 + rng.next() % (h // 2)
        v = rng.next() & 255
        if rng.next() % 3 == 0:
            x = 0
        if rng.next() % 3 == 0:
            y = 0
        if rng.next() % 4 == 0:
            rw = w - x
        if rng.next() % 4 == 0:
            rh = h - y
        img[y:y + rh, x:x + rw] = v
    return img


def gen_black():
    rng = Mulberry32(909)
    cases = []
    for c in range(12):
        w = 40 + rng.next() % 100
        h = 30 + rng.next() % 60
        img = gen_black_img(rng, w, h)
        unit = [1.5, 3.0, 5.0, 8.25][rng.next() % 4]
        out = remove_black_contours_at_edges_of_image(img.copy(), unit)
        cases.append({"w": w, "h": h, "unit": unit, "sha": sha(out), "changed": int((out != img).sum())})
    return {"seed": 909, "cases": cases}


# ---------------------------------------------------------------- page, warp, prepare
PAGE_W, PAGE_H = 700, 500
PAGE_STAFFS = [(50, False), (170, True), (290, False)]
PAGE_XS = [20.0 + 40.0 * i for i in range(17)]


def page_grid(base):
    ys = []
    for x in PAGE_XS:
        off = 0.025 * (x - 20) + 3 * math.sin(x / 70.0)
        ys.append([base + 10.0 * k + off for k in range(5)])
    return ys


def make_page():
    page = np.full((PAGE_H, PAGE_W), 255, np.uint8)
    xs_grad = np.arange(200, 600)
    page[440:490, 200:600] = ((xs_grad // 3) % 200 + 40).astype(np.uint8)[None, :]
    page[100:160, 0:30] = 15
    for base, _ in PAGE_STAFFS:
        ys = page_grid(base)
        for k in range(5):
            pts = np.array([[int(round(x)), int(round(y[k]))] for x, y in zip(PAGE_XS, ys)], np.int32)
            cv2.polylines(page, [pts.reshape(-1, 1, 2)], False, 30, 1)
        for j in range(6):
            cx = 70 + j * 90
            cy = int(round(ys[(cx - 20) // 40][3]))
            cv2.circle(page, (cx, cy), 6, 20, -1)
            cv2.line(page, (cx + 6, cy), (cx + 6, cy - 35), 20, 2)
    page[0:6, 300:420] = 25  # blob on the top edge
    return page


def gen_page_cases(page):
    dbg = Debug(None, "x.png", False)
    # warp cases on page crops
    rng = Mulberry32(8080)
    warp = []
    for (cw, ch) in [(400, 260), (300, 200), (650, 150), (180, 300), (600, 400), (500, 300), (450, 250), (350, 220), (420, 280), (380, 240)]:
        img = page[:ch, :cw].copy()
        xs, ys = gen_staff(rng, 30, ch - 70)
        s = mk_staff(xs, ys)
        dw = dewarp_staff_image(img, s, 0, dbg)
        out = dw.dewarp(img)
        t = dw.tform
        rec = {"cw": cw, "ch": ch, "ok": t is not None, "sha": sha(out)}
        if t is not None:
            rec["simplices"] = arr(t.triangulation.simplices, np.int32)
            rec["affine"] = arr([np.full(6, np.nan) if m is None else m.reshape(-1) for m in t.affine_matrices],
                                np.float64)
        warp.append(rec)
    # prepare
    staffs, multis = [], []
    for base, grand in PAGE_STAFFS:
        s = mk_staff(PAGE_XS, page_grid(base), grand)
        staffs.append(s)
        multis.append(MultiStaff([s], []))
    regs = StaffRegions(multis)
    prep = []
    for i, s in enumerate(staffs):
        img, t = prepare_staff_image(dbg, i, s, page.copy(), regs)
        prep.append({"sha": sha(img), "shape": list(img.shape), "tsummary": arr(summary(t), np.float64),
                     "tx": arr([p.x for p in t.grid], np.float64),
                     "ty": arr([v for p in t.grid for v in p.y], np.float64), "tgrand": bool(t.is_grandstaff)})
    return {"seed": 8080, "warp": warp, "prepare": prep,
            "grids": [{"base": b, "grand": g, "ys": arr(page_grid(b), np.float64)} for b, g in PAGE_STAFFS]}


def generate(out_dir: str) -> None:
    page = make_page()
    data = {
        "cv2": cv2.__version__, "numpyVersion": np.__version__,
        "rngCheck": [(lambda r: [r.next() for _ in range(5)])(Mulberry32(42)), [Mulberry32(42).u53()]],
        "numpy": gen_numpy(),
        "staff": gen_staff_cases(),
        "ensure": gen_ensure(),
        "regions": gen_regions(),
        "canvas": gen_canvas(),
        "span": gen_span(),
        "crop": gen_crop(),
        "black": gen_black(),
        "pageW": PAGE_W, "pageH": PAGE_H, "page": arr(page, np.uint8),
        "pageCases": gen_page_cases(page),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "glue.json"), "w") as f:
        json.dump(data, f, separators=(",", ":"))


if __name__ == "__main__":
    generate(sys.argv[1])
'''


def run_fixtures(out_dir: str, only: list[str] | None = None) -> int:
    import types

    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    os.environ.setdefault("BEATSCRIBE_SHEETS", str(Path(__file__).resolve().parents[2] / "Sheets"))
    for name, src in FIXTURE_GENERATORS.items():
        if only and name not in only:
            continue
        mod = types.ModuleType(f"homr_staff_fixture_{name}")
        mod.__file__ = __file__
        exec(compile(src, f"<fixture gen_{name}.py>", "exec"), mod.__dict__)
        print("fixture", name)
        mod.generate(out_dir)
    return 0


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--fixtures":
        sys.exit(run_fixtures(sys.argv[2], sys.argv[3:] or None))
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out_root")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    sys.exit(run_image(args))


if __name__ == "__main__":
    main()
