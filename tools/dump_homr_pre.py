"""
Dump every intermediate of homr 0.6.2 stage (a) — image -> segmentation
predictions (homr.main.load_and_preprocess_predictions) — for the TS port
parity check (scripts/homr-port/pre-check.ts).

Derived from homr (https://github.com/liebharc/homr), AGPL-3.0. Wraps (does
NOT copy or edit) homr/main.py, autocrop.py, resize.py, color_adjust.py,
segmentation/inference_segnet.py, noise_filtering.py, staff_detection.py.

The REAL homr.main.load_and_preprocess_predictions runs (CPU, fp32 segnet, no
cache, no debug); the module attributes it calls are wrapped at runtime to
record their inputs/outputs. The installed package is not edited.

Usage (repo root):
    sidecar\\.venv\\Scripts\\python.exe sidecar\\tools\\dump_homr_pre.py <image> <outDir>
    sidecar\\.venv\\Scripts\\python.exe sidecar\\tools\\dump_homr_pre.py --fixtures <fixtureDir> <image>

Writes <outDir>/<stem>/meta.json + one raw file per array (<name>.u8, row-major,
uint8; shape/dtype/original dtype in meta.json):
    decoded               cv2.imread result, BGR (H,W,3)  — JPEG: feed this to TS
    autocrop              after autocrop                  (H,W,3)
    resized               after resize_image (PIL bicubic) (H,W,3)
    clahe                 after apply_clahe               (H,W)
    patches               segnet argmax per 320x320 window, in homr's order (N,320,320)
    merged                merge_patches output (int64 in homr; values 0..5)  (H,W)
    pred_<k>              get_predictions output, k in original, preprocessed,
                          notehead, symbols, staff, clefs_keys, stems_rest
    noise_grid            noise_filtering.create_grid output (uint8 grid)
    noise_mask            create_noise_grid result (absent when None)
    filt_<k>              filter_predictions output (same keys as pred_)
    staff_strong          make_lines_stronger(staff, (1, 2))

--fixtures mode writes small cv2/PIL reference fixtures (JSON, base64 arrays)
for the unit tests in tests/homr-pre-*.spec.ts, cut from <image>.
"""

from __future__ import annotations

import argparse
import base64
import json
import platform
import sys
import zlib
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)

import homr.main as homr_main  # noqa: E402
from homr import color_adjust, noise_filtering  # noqa: E402
from homr.segmentation import inference_segnet  # noqa: E402

PRED_KEYS = ("original", "preprocessed", "notehead", "symbols", "staff", "clefs_keys", "stems_rest")


class Recorder:
    def __init__(self, out: Path) -> None:
        self.out = out
        self.arrays: dict[str, Any] = {}
        self.timings: dict[str, float] = {}
        self.info: dict[str, Any] = {}

    def save(self, name: str, arr: np.ndarray) -> None:
        a = np.asarray(arr)
        orig_dtype = str(a.dtype)
        if a.dtype != np.uint8:
            if a.min() < 0 or a.max() > 255:
                raise ValueError(f"{name}: values out of uint8 range")
            a = a.astype(np.uint8)
        a = np.ascontiguousarray(a)
        (self.out / f"{name}.u8").write_bytes(a.tobytes())
        self.arrays[name] = {"file": f"{name}.u8", "shape": list(a.shape), "dtype": "uint8", "origDtype": orig_dtype}


def install_wrappers(rec: Recorder) -> None:
    def timed(name, fn):
        def w(*a, **k):
            t = perf_counter()
            r = fn(*a, **k)
            rec.timings[name] = rec.timings.get(name, 0.0) + (perf_counter() - t) * 1000
            return r
        return w

    orig_imread = homr_main.cv2.imread  # cv2 module shared: wrap via homr_main namespace only

    class Cv2Proxy:
        def __getattr__(self, n):
            return getattr(cv2, n)

        def imread(self, *a, **k):
            img = orig_imread(*a, **k)
            rec.save("decoded", img)
            return img

    homr_main.cv2 = Cv2Proxy()  # type: ignore[assignment]

    orig_autocrop = homr_main.autocrop

    def autocrop(img):
        r = timed("autocrop", orig_autocrop)(img)
        rec.info["autocropped"] = r.shape != img.shape
        rec.save("autocrop", r)
        return r

    homr_main.autocrop = autocrop

    orig_resize = homr_main.resize_image

    def resize_image(img):
        r = timed("resize", orig_resize)(img)
        rec.save("resized", r)
        return r

    homr_main.resize_image = resize_image

    orig_clahe = color_adjust.apply_clahe

    def apply_clahe(img):
        r = timed("clahe", orig_clahe)(img)
        rec.save("clahe", r)
        return r

    color_adjust.apply_clahe = apply_clahe

    orig_merge = inference_segnet.merge_patches

    def merge_patches(patches, image_shape, win_size, step_size):
        rec.save("patches", np.stack(patches, 0))
        rec.info["numWindows"] = len(patches)
        r = timed("merge", orig_merge)(patches, image_shape, win_size, step_size)
        rec.save("merged", r)
        return r

    inference_segnet.merge_patches = merge_patches

    orig_get = homr_main.get_predictions

    def get_predictions(*a, **k):
        p = timed("get_predictions(segnet+merge)", orig_get)(*a, **k)
        for key in PRED_KEYS:
            rec.save(f"pred_{key}", getattr(p, key))
        return p

    homr_main.get_predictions = get_predictions

    orig_grid = noise_filtering.create_grid

    def create_grid(gray, M, N):
        g = orig_grid(gray, M, N)
        rec.save("noise_grid", g)
        rec.info["noiseTile"] = [int(M), int(N)]
        return g

    noise_filtering.create_grid = create_grid

    orig_handle = noise_filtering.handle_filter_results

    def handle_filter_results(filtered, total, mask):
        r = orig_handle(filtered, total, mask)
        rec.info["noiseFiltered"] = [int(filtered), int(total)]
        rec.info["noiseMaskApplied"] = r is not None
        if r is not None:
            rec.save("noise_mask", r)
        return r

    noise_filtering.handle_filter_results = handle_filter_results

    orig_filter = homr_main.filter_predictions

    def filter_predictions(p, debug):
        r = timed("filter", orig_filter)(p, debug)
        for key in PRED_KEYS:
            rec.save(f"filt_{key}", getattr(r, key))
        return r

    homr_main.filter_predictions = filter_predictions

    orig_mls = homr_main.make_lines_stronger

    def make_lines_stronger(img, ks):
        r = timed("make_lines_stronger", orig_mls)(img, ks)
        rec.save("staff_strong", r)
        return r

    homr_main.make_lines_stronger = make_lines_stronger


def dump(image: Path, out_root: Path) -> None:
    out = out_root / image.stem
    out.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out)
    install_wrappers(rec)
    t0 = perf_counter()
    preds, _debug = homr_main.load_and_preprocess_predictions(str(image), False, False, False)
    total = (perf_counter() - t0) * 1000
    # Sanity: the final object equals what we recorded.
    assert np.array_equal(preds.staff, np.fromfile(out / "staff_strong.u8", np.uint8).reshape(preds.staff.shape))
    meta = {
        "image": str(image),
        "totalMs": total,
        "timingsMs": rec.timings,
        "info": rec.info,
        "arrays": rec.arrays,
        "versions": {
            "python": platform.python_version(),
            "cv2": cv2.__version__,
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
            "PIL": __import__("PIL").__version__,
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{image.name}: {total:.0f} ms, {len(rec.arrays)} arrays -> {out}")


# ------------------------------------------------------------------ fixtures


def enc(a: np.ndarray) -> dict[str, Any]:
    a = np.ascontiguousarray(a)
    return {"shape": list(a.shape), "dtype": str(a.dtype), "zb64": base64.b64encode(zlib.compress(a.tobytes(), 9)).decode()}


def fixtures(fix_dir: Path, image: Path) -> None:
    from PIL import Image

    from homr.autocrop import autocrop
    from homr.color_adjust import apply_clahe
    from homr.resize import calc_target_image_size
    from homr.staff_detection import make_lines_stronger

    fix_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    img = cv2.imread(str(image))
    h, w = img.shape[:2]

    # resize: PIL bicubic up + down on a real crop (BGR passed as PIL "RGB")
    crop = np.ascontiguousarray(img[h // 3 : h // 3 + 40, w // 4 : w // 4 + 50])
    cases = []
    for tw, th in [(97, 77), (23, 19), (50, 61), (1920, round(40 * 1920 / 50))]:
        if tw == 1920:
            out = np.array(Image.fromarray(crop).resize((tw, th)))
            cases.append({"w": tw, "h": th, "out_sha": __import__("hashlib").sha256(out.tobytes()).hexdigest()})
        else:
            cases.append({"w": tw, "h": th, "out": enc(np.array(Image.fromarray(crop).resize((tw, th))))})
    sizes = [[ww, hh, *calc_target_image_size(ww, hh)] for ww, hh in [(492, 596), (1333, 1333), (490, 963), (376, 531), (1920, 7), (3000, 2001), (641, 333), (2560, 1441)]]
    (fix_dir / "resize.json").write_text(json.dumps({"input": enc(crop), "cases": cases, "targetSizes": sizes}))

    # CLAHE: real gray crops with odd sizes (padding path) + exact multiple + tiny
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cl = []
    for ch, cw in [(90, 117), (64, 64), (7, 9), (41, 160)]:
        y0, x0 = h // 5, w // 6
        g = np.ascontiguousarray(gray[y0 : y0 + ch, x0 : x0 + cw])
        if g.shape != (ch, cw):
            g = rng.integers(0, 256, (ch, cw), dtype=np.uint8)
        cl.append({"in": enc(g), "out": enc(apply_clahe(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)))})
    noisy = rng.integers(0, 256, (55, 70), dtype=np.uint8)
    noisy[:20] //= 4
    cl.append({"in": enc(noisy), "out": enc(apply_clahe(cv2.cvtColor(noisy, cv2.COLOR_GRAY2BGR)))})
    (fix_dir / "clahe.json").write_text(json.dumps({"cases": cl}))

    # autocrop: synthetic pages where a crop happens + random blobs for contours
    ac = []
    small = cv2.resize(img, (30, 36), interpolation=cv2.INTER_AREA)
    # A white "paper" region (dominant colour) placed at >= 25% offsets on a
    # dark background, with real music pasted inside it -> the crop path runs.
    # The last case has offsets < 25% -> the full-page path.
    for (cw, chh, ox, oy, bg) in [(80, 100, 20, 25, 0), (90, 96, 26, 30, 40), (80, 100, 12, 30, 0)]:
        canvas = np.full((chh, cw, 3), bg, np.uint8)
        canvas[oy:, ox:] = 255
        px, py = ox + 8, oy + 8
        sub = small[: chh - py - 4, : cw - px - 4]
        canvas[py : py + sub.shape[0], px : px + sub.shape[1]] = sub
        r = autocrop(canvas)
        ac.append({"in": enc(canvas), "out": enc(r)})
    blobs = []
    for i in range(6):
        m = (rng.random((60, 80)) > 0.55).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        if i == 5:
            m[:] = 0
            m[5:15, 5:15] = 255
            m[30:40, 50:60] = 255  # equal-area tie
        cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        blobs.append({
            "in": enc(m),
            "contours": [{"area": float(cv2.contourArea(c)), "rect": list(cv2.boundingRect(c))} for c in cs],
        })
    (fix_dir / "autocrop.json").write_text(json.dumps({"cases": ac, "contours": blobs}))

    # merge_patches with a small window (the function is generic in win/step)
    mp = []
    for shape, win, step in [((70, 65), 32, 32), ((20, 25), 32, 32), ((64, 96), 32, 32), ((50, 50), 16, 12)]:
        n = 0
        for iy in range(0, shape[0], step):
            for ix in range(0, shape[1], step):
                n += 1
        patches = [rng.integers(0, 6, (win, win)).astype(np.int64) for _ in range(n)]
        merged = inference_segnet.merge_patches(patches, shape, win, step)  # wrappers not installed here
        mp.append({"shape": list(shape), "win": win, "step": step, "patches": enc(np.stack(patches).astype(np.uint8)), "out": enc(merged.astype(np.uint8))})
    (fix_dir / "merge.json").write_text(json.dumps({"cases": mp}))

    # noise filter: synthetic staff masks (clean lines; lines + heavy noise in a region)
    nf = []
    for noisy_region in [False, True, "all"]:
        H, W = 180, 230
        staff = np.zeros((H, W), np.uint8)
        for y in range(20, H, 9):
            staff[y, 10 : W - 10] = 1
        if noisy_region is True:
            staff[40:110, 60:150] = (rng.random((70, 90)) > 0.5).astype(np.uint8)
        elif noisy_region == "all":
            staff[:, :] = (rng.random((H, W)) > 0.5).astype(np.uint8)
        gray255 = 255 * staff
        M, N = H // 20, W // 20
        grid = noise_filtering.create_grid(gray255, M, N)
        mask = np.zeros(gray255.shape, np.uint8)
        dbg = cv2.cvtColor(gray255, cv2.COLOR_GRAY2BGR)
        f, t = noise_filtering.apply_noise_filter(grid, mask, dbg, M, N)
        res = noise_filtering.handle_filter_results(f, t, mask)
        nf.append({"staff": enc(staff), "grid": enc(grid), "filtered": f, "total": t, "mask": enc(res) if res is not None else None})
    (fix_dir / "noise.json").write_text(json.dumps({"cases": nf}))

    # make_lines_stronger
    ml = []
    for _ in range(2):
        m = (rng.random((33, 41)) > 0.8).astype(np.uint8)
        ml.append({"in": enc(m), "out": enc(make_lines_stronger(m, (1, 2)))})
    (fix_dir / "lines.json").write_text(json.dumps({"cases": ml}))
    print("fixtures ->", fix_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", type=Path)
    ap.add_argument("image", type=Path)
    ap.add_argument("outDir", type=Path, nargs="?")
    a = ap.parse_args()
    if a.fixtures:
        fixtures(a.fixtures, a.image)
    else:
        if a.outDir is None:
            sys.exit("outDir required")
        dump(a.image.resolve(), a.outDir)


if __name__ == "__main__":
    main()
