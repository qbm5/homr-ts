"""
Dump homr's model inputs/outputs for the browser-parity spike (P1).

Runs homr's normal pipeline (homr.main.process_image, CPU / fp32 models, the
same configuration the sidecar uses on a machine without CUDA) on one image
and, by monkeypatching at runtime (the installed package is NOT edited):

  * Staff2Score.predict  -> for every staff, the exact uint8 grayscale array
    handed to predict (raw bytes + shape JSON + PNG), the encoder output
    (float32 raw), and the predicted symbols as token strings AND vocabulary
    indices for all five heads.
  * Segnet.run           -> the first real input batch [N,3,320,320] float32
    and its argmax map [N,320,320] uint8, plus per-batch timings and the total
    number of 320x320 windows homr ran.
  * Config vocabularies  -> vocab.json (index -> token, exported from homr's
    own Config, nothing hand-copied).

Usage (from the repo root):
    sidecar\\.venv\\Scripts\\python.exe sidecar\\tools\\dump_homr_staffs.py <image> <outDir> [--with-title]

Writes into <outDir>/<image-stem>/ and <outDir>/vocab.json. The image is copied
into the output dir first so homr's .musicxml / teaser side files never land
next to the source image.

By default homr's title OCR (RapidOCR, run on a background thread concurrently
with the staff transformer) is stubbed out so it does not pollute the native
per-staff timings. Pass --with-title to keep it.

Output layout (<outDir>/<stem>/):
    meta.json                  timings, window counts, staff list (see below)
    staff_NN.u8                raw uint8 grayscale, row-major, shape in meta
    staff_NN.png               same, for eyeballing
    staff_NN.encoder.f32       encoder output, float32 raw, shape in meta
    staff_NN.symbols.json      {"steps": [...], "eos": bool, "numSteps": int}
    segnet_batch.f32           first segnet input batch, float32 raw [N,3,320,320]
    segnet_argmax.u8           its argmax over classes, uint8 raw [N,320,320]
    result.musicxml            homr's final output for reference
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
from concurrent.futures import Future
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)

import homr.main as homr_main  # noqa: E402
from homr.main import ProcessingConfig, process_image  # noqa: E402
from homr.music_xml_generator import XmlGeneratorArguments  # noqa: E402
from homr.segmentation import inference_segnet  # noqa: E402
from homr.transformer.configs import Config  # noqa: E402
from homr.transformer.staff2score import Staff2Score  # noqa: E402

HEADS = ("rhythm", "pitch", "lift", "articulation", "position")


def export_vocab(out_dir: Path) -> dict[str, dict[str, int]]:
    cfg = Config()
    vocabs = {
        "rhythm": cfg.rhythm_vocab,
        "pitch": cfg.pitch_vocab,
        "lift": cfg.lift_vocab,
        "articulation": cfg.articulation_vocab,
        "position": cfg.position_vocab,
    }
    exported: dict[str, Any] = {}
    for head, vocab in vocabs.items():
        size = len(vocab)
        by_index = [""] * size
        for token, idx in vocab.items():
            if not (0 <= idx < size) or by_index[idx]:
                raise RuntimeError(f"vocab {head} is not a dense 0..n-1 mapping (index {idx})")
            by_index[idx] = token
        exported[head] = by_index
    exported["_meta"] = {
        "bos_token": cfg.bos_token,
        "eos_token": cfg.eos_token,
        "nonote_token": cfg.nonote_token,
        "pad_token": cfg.pad_token,
        "max_seq_len": cfg.max_seq_len,
        "decoder_depth": cfg.decoder_depth,
        "decoder_heads": cfg.decoder_heads,
        "decoder_dim": cfg.decoder_dim,
        "encoder_path": os.path.basename(cfg.filepaths.encoder_path),
        "decoder_path": os.path.basename(cfg.filepaths.decoder_path),
    }
    (out_dir / "vocab.json").write_text(json.dumps(exported, indent=1), encoding="utf-8")
    return vocabs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out_dir")
    ap.add_argument("--with-title", action="store_true", help="keep homr's title OCR")
    args = ap.parse_args()

    src = Path(args.image).resolve()
    root = Path(args.out_dir).resolve()
    out = root / src.stem
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    vocabs = export_vocab(root)

    work_image = out / ("input" + src.suffix)
    shutil.copyfile(src, work_image)

    meta: dict[str, Any] = {
        "image": str(src),
        "python": sys.version.split()[0],
        "onnxruntime": ort.__version__,
        "providers": ort.get_available_providers(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpuCount": os.cpu_count(),
        "useGpuInference": False,
        "titleOcr": bool(args.with_title),
        "segnet": {"loadMs": None, "batches": [], "windows": 0, "batchSize": None},
        "transformerLoadMs": None,
        "staffs": [],
    }

    # ---- segnet hooks ---------------------------------------------------
    seg_cls = inference_segnet.Segnet
    orig_seg_init = seg_cls.__init__
    orig_seg_run = seg_cls.run
    orig_inference = inference_segnet.inference

    def seg_init(self: Any, *a: Any, **kw: Any) -> None:
        t0 = perf_counter()
        orig_seg_init(self, *a, **kw)
        meta["segnet"]["loadMs"] = (perf_counter() - t0) * 1000

    def seg_run(self: Any, input_data: np.ndarray) -> np.ndarray:
        t0 = perf_counter()
        res = orig_seg_run(self, input_data)
        ms = (perf_counter() - t0) * 1000
        n = int(input_data.shape[0])
        meta["segnet"]["batches"].append({"n": n, "ms": ms})
        meta["segnet"]["windows"] += n
        if meta["segnet"]["batchSize"] is None:
            meta["segnet"]["batchSize"] = n
            batch = np.ascontiguousarray(input_data.astype(np.float32))
            batch.tofile(out / "segnet_batch.f32")
            am = np.argmax(res, axis=1).astype(np.uint8)
            np.ascontiguousarray(am).tofile(out / "segnet_argmax.u8")
            meta["segnet"]["dumpedBatch"] = {
                "inputFile": "segnet_batch.f32",
                "inputShape": list(batch.shape),
                "argmaxFile": "segnet_argmax.u8",
                "argmaxShape": list(am.shape),
                "outputShape": list(res.shape),
                "outputDtype": str(res.dtype),
                "numClasses": int(res.shape[1]),
            }
        return res

    def timed_inference(*a: Any, **kw: Any) -> Any:
        t0 = perf_counter()
        r = orig_inference(*a, **kw)
        meta["segnet"]["totalMs"] = (perf_counter() - t0) * 1000
        meta["segnet"]["args"] = {k: v for k, v in kw.items() if isinstance(v, (int, bool))}
        img = a[0]
        meta["segnet"]["imageShape"] = list(img.shape)
        return r

    seg_cls.__init__ = seg_init  # type: ignore[method-assign]
    seg_cls.run = seg_run  # type: ignore[method-assign]
    inference_segnet.inference = timed_inference

    # ---- transformer hooks ----------------------------------------------
    orig_s2s_init = Staff2Score.__init__
    orig_predict = Staff2Score.predict

    def s2s_init(self: Any, config: Config) -> None:
        t0 = perf_counter()
        orig_s2s_init(self, config)
        meta["transformerLoadMs"] = (perf_counter() - t0) * 1000
        timings: dict[str, Any] = {}
        self._spike_timings = timings
        enc_gen = self.encoder.generate
        dec_gen = self.decoder.generate

        def enc(x: np.ndarray) -> Any:
            t = perf_counter()
            r = enc_gen(x)
            timings["encoderMs"] = (perf_counter() - t) * 1000
            timings["encoderOut"] = r
            return r

        def dec(*a: Any, **kw: Any) -> Any:
            t = perf_counter()
            r = dec_gen(*a, **kw)
            timings["decoderMs"] = (perf_counter() - t) * 1000
            return r

        self.encoder.generate = enc
        self.decoder.generate = dec

    def predict(self: Any, image: np.ndarray) -> Any:
        idx = len(meta["staffs"])
        img = np.ascontiguousarray(image)
        if img.dtype != np.uint8 or img.ndim != 2:
            raise RuntimeError(f"unexpected staff image {img.dtype} {img.shape}")
        name = f"staff_{idx:02d}"
        img.tofile(out / f"{name}.u8")
        cv2.imwrite(str(out / f"{name}.png"), img)

        t0 = perf_counter()
        result = orig_predict(self, image)
        total_ms = (perf_counter() - t0) * 1000
        t = self._spike_timings
        enc_out = np.ascontiguousarray(np.asarray(t.pop("encoderOut"), dtype=np.float32))
        enc_out.tofile(out / f"{name}.encoder.f32")

        steps = []
        for sym in result:
            entry: dict[str, Any] = {}
            for head in HEADS:
                tok = getattr(sym, head)
                entry[head] = tok
                entry[head + "Idx"] = vocabs[head][tok]
            steps.append(entry)
        max_len = self.config.max_seq_len
        eos = len(result) < max_len
        num_steps = len(result) + (1 if eos else 0)  # decoder runs incl. the EOS step
        (out / f"{name}.symbols.json").write_text(
            json.dumps({"steps": steps, "eos": eos, "numSteps": num_steps}, indent=0),
            encoding="utf-8",
        )
        meta["staffs"].append(
            {
                "index": idx,
                "file": f"{name}.u8",
                "png": f"{name}.png",
                "shape": list(img.shape),
                "encoderFile": f"{name}.encoder.f32",
                "encoderShape": list(enc_out.shape),
                "symbolsFile": f"{name}.symbols.json",
                "numSymbols": len(result),
                "numSteps": num_steps,
                "eos": eos,
                "encoderMs": t["encoderMs"],
                "decoderMs": t["decoderMs"],
                "decoderMsPerStep": t["decoderMs"] / max(1, num_steps),
                "predictMs": total_ms,
            }
        )
        return result

    Staff2Score.__init__ = s2s_init  # type: ignore[method-assign]
    Staff2Score.predict = predict  # type: ignore[method-assign]

    if not args.with_title:

        def no_title(*_a: Any, **_kw: Any) -> Future[str]:
            f: Future[str] = Future()
            f.set_result("")
            return f

        homr_main.detect_title = no_title  # type: ignore[assignment]

    # ---- run --------------------------------------------------------------
    config = ProcessingConfig(
        enable_debug=False,
        enable_cache=False,
        write_staff_positions=False,
        read_staff_positions=False,
        selected_staff=-1,
        use_gpu_inference=False,
    )
    xml_args = XmlGeneratorArguments(large_page=None, metronome=None, tempo=None)
    t0 = perf_counter()
    process_image(str(work_image), config, xml_args)
    meta["processImageMs"] = (perf_counter() - t0) * 1000

    xml_path = work_image.with_suffix(".musicxml")
    if xml_path.exists():
        shutil.move(str(xml_path), out / "result.musicxml")

    staffs = meta["staffs"]
    meta["summary"] = {
        "numStaffs": len(staffs),
        "segnetWindows": meta["segnet"]["windows"],
        "segnetInferMs": sum(b["ms"] for b in meta["segnet"]["batches"]),
        "segnetMsPerWindow": (
            sum(b["ms"] for b in meta["segnet"]["batches"]) / max(1, meta["segnet"]["windows"])
        ),
        "encoderMsTotal": sum(s["encoderMs"] for s in staffs),
        "decoderMsTotal": sum(s["decoderMs"] for s in staffs),
        "decoderStepsTotal": sum(s["numSteps"] for s in staffs),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta["summary"], indent=1))


if __name__ == "__main__":
    main()
