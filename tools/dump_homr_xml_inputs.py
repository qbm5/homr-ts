"""
Reference dumps for porting homr's "transformer tokens -> MusicXML" stage to TS.

The installed homr package is NOT edited; everything is monkeypatched at runtime.

Mode 1 (default): run homr's normal process_image on one image (CPU) and dump
the symbol-side inputs/outputs of the post-transformer stages.

    python dump_homr_xml_inputs.py <image> <outDir> [--with-title]

  Writes <outDir>/vocab.json and <outDir>/<image-stem>/ containing
    result.musicxml            homr's final file (moved byte-for-byte)
    generate_xml.to_string.xml exact generate_xml(...).to_string() result
    inputs.json                see build of `info` below
  (the image is copied into the output dir first so homr's side files never
  land next to the source image).

Mode 2: differential-test corpus, no image needed. Runs homr's REAL
parse_staffs / predict_best filter / remove_duplicated_symbols / generate_xml
on synthetic token streams (pixel side stubbed out).

    python dump_homr_xml_inputs.py --fuzz <outDir> [--seed N] [--cases K]

  Writes <outDir>/case_NNNN.json (+ vocab.json) per case.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import importlib.util
import io
import json
import os
import random
import shutil
import sys
import traceback
from concurrent.futures import Future
from pathlib import Path
from time import perf_counter
from typing import Any

sys.dont_write_bytecode = True  # loading the sibling tool must not leave __pycache__ in sidecar/tools

HEADS = ("rhythm", "pitch", "lift", "articulation", "position")


def sym_json(s: Any) -> dict[str, str]:
    return {h: getattr(s, h) for h in HEADS}


def syms_json(seq: Any) -> list[dict[str, str]]:
    return [sym_json(s) for s in seq]


def load_export_vocab() -> Any:
    """Reuse export_vocab from the sibling dump_homr_staffs.py (by path)."""
    path = Path(__file__).with_name("dump_homr_staffs.py")
    spec = importlib.util.spec_from_file_location("dump_homr_staffs_sibling", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.export_vocab


# --------------------------------------------------------------------------
# Mode 1
# --------------------------------------------------------------------------


def run_image(args: argparse.Namespace) -> int:
    import onnxruntime as ort

    ort.set_default_logger_severity(3)

    import homr.main as homr_main
    import homr.staff_parsing as sp
    from homr.main import ProcessingConfig, process_image
    from homr.music_xml_generator import XmlGeneratorArguments
    from homr.transformer.staff2score import Staff2Score

    src = Path(args.image).resolve()
    root = Path(args.out_dir).resolve()
    out = root / src.stem
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    load_export_vocab()(root)

    work_image = out / ("input" + src.suffix)
    shutil.copyfile(src, work_image)

    xml_args = XmlGeneratorArguments(large_page=None, metronome=None, tempo=None)
    info: dict[str, Any] = {
        "image": str(src),
        "homrVersion": importlib.metadata.version("homr"),
        "titleOcr": bool(args.with_title),
        "selectedStaff": -1,
        "xmlArgs": {
            "largePage": xml_args.large_page,
            "metronome": xml_args.metronome,
            "tempo": xml_args.tempo,
        },
        "systemsBefore": None,
        "systems": [],
        "numVoices": None,
        "ensureSameNumberChanged": None,
        "staffCalls": [],
        "removeDuplicated": [],
        "parseStaffsResult": None,
        "generateXml": None,
        "timingsMs": {},
    }
    state: dict[str, Any] = {"systems": [], "pending_raw": None}

    # -- _ensure_same_number_of_staffs
    orig_ensure = sp._ensure_same_number_of_staffs

    def ensure(staffs: Any, image: Any) -> Any:
        before = list(staffs)
        info["systemsBefore"] = [len(m.staffs) for m in before]
        res = orig_ensure(staffs, image)
        state["systems"] = res
        info["ensureSameNumberChanged"] = len(res) != len(before) or any(
            a is not b for a, b in zip(res, before)
        )
        info["numVoices"] = len(res[0].staffs) if len(res) else 0
        info["systems"] = [
            {
                "numStaffs": len(m.staffs),
                "staffs": [
                    {
                        "isGrandstaff": bool(s.is_grandstaff),
                        "minX": float(s.min_x),
                        "maxX": float(s.max_x),
                        "minY": float(s.min_y),
                        "maxY": float(s.max_y),
                    }
                    for s in m.staffs
                ],
            }
            for m in res
        ]
        return res

    sp._ensure_same_number_of_staffs = ensure  # type: ignore[assignment]

    # -- Staff2Score.predict (raw, per call)
    orig_predict = Staff2Score.predict

    def predict(self: Any, image: Any) -> Any:
        res = orig_predict(self, image)
        state["pending_raw"] = syms_json(res)
        return res

    Staff2Score.predict = predict  # type: ignore[method-assign]

    # -- parse_staff_image
    orig_psi = sp.parse_staff_image

    def psi(debug: Any, index: int, staff: Any, image: Any, regions: Any, config: Any) -> Any:
        systems = state["systems"]
        n_sys = max(1, len(systems))
        voice, system = index // n_sys, index % n_sys
        identity_ok = (
            system < len(systems)
            and voice < len(systems[system].staffs)
            and staff is systems[system].staffs[voice]
        )
        is_grand = bool(staff.is_grandstaff)
        state["pending_raw"] = None
        res = orig_psi(debug, index, staff, image, regions, config)
        info["staffCalls"].append(
            {
                "index": index,
                "voice": voice,
                "system": system,
                "identityOk": bool(identity_ok),
                "isGrandstaff": is_grand,
                "raw": state["pending_raw"],
                "filtered": syms_json(res),
            }
        )
        return res

    sp.parse_staff_image = psi  # type: ignore[assignment]

    # -- remove_duplicated_symbols
    orig_rds = sp.remove_duplicated_symbols

    def rds(symbols: Any, *a: Any, **kw: Any) -> Any:
        inp = syms_json(symbols)
        res = orig_rds(symbols, *a, **kw)
        info["removeDuplicated"].append({"input": inp, "output": syms_json(res)})
        return res

    sp.remove_duplicated_symbols = rds  # type: ignore[assignment]

    # -- parse_staffs (as imported into homr.main)
    orig_parse_staffs = homr_main.parse_staffs

    def parse_staffs(*a: Any, **kw: Any) -> Any:
        res = orig_parse_staffs(*a, **kw)
        info["parseStaffsResult"] = [syms_json(v) for v in res]
        return res

    homr_main.parse_staffs = parse_staffs  # type: ignore[assignment]

    # -- generate_xml (as imported into homr.main)
    orig_gen = homr_main.generate_xml
    xml_str_path = out / "generate_xml.to_string.xml"

    def gen(a: Any, staffs: Any, title: str) -> Any:
        info["generateXml"] = {
            "args": {
                "largePage": a.large_page,
                "metronome": a.metronome,
                "tempo": a.tempo,
            },
            "title": title,
            "staffs": [syms_json(v) for v in staffs],
        }
        el = orig_gen(a, staffs, title)
        with open(xml_str_path, "w", encoding="utf-8", newline="") as f:
            f.write(el.to_string())
        return el

    homr_main.generate_xml = gen  # type: ignore[assignment]

    if not args.with_title:

        def no_title(*_a: Any, **_kw: Any) -> Future[str]:
            f: Future[str] = Future()
            f.set_result("")
            return f

        homr_main.detect_title = no_title  # type: ignore[assignment]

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
    info["timingsMs"]["processImage"] = (perf_counter() - t0) * 1000

    xml_path = work_image.with_suffix(".musicxml")
    if xml_path.exists():
        shutil.move(str(xml_path), out / "result.musicxml")
    if error:
        info["error"] = error
    (out / "inputs.json").write_text(
        json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8"
    )

    calls = info["staffCalls"]
    print(
        json.dumps(
            {
                "outDir": str(out),
                "numVoices": info["numVoices"],
                "numSystems": len(info["systems"]),
                "numStaffCalls": len(calls),
                "tokensPerCall": [
                    {"raw": len(c["raw"] or []), "filtered": len(c["filtered"])} for c in calls
                ],
                "identityOkAll": all(c["identityOk"] for c in calls),
                "ensureSameNumberChanged": info["ensureSameNumberChanged"],
                "resultMusicxmlExists": (out / "result.musicxml").exists(),
                "error": error,
            },
            indent=1,
        )
    )
    return 1 if error else 0


# --------------------------------------------------------------------------
# Mode 2
# --------------------------------------------------------------------------


class FakeStaff:
    def __init__(self, is_grandstaff: bool, k: int) -> None:
        self.is_grandstaff = is_grandstaff
        self.min_x = 0.0
        self.max_x = 100.0
        self.min_y = float(k * 10)
        self.max_y = float(k * 10 + 5)


class FakeMulti:
    def __init__(self, staffs: list[FakeStaff]) -> None:
        self.staffs = staffs


class FakeDebug:
    debug = False


class DummyRegions:
    def __init__(self, *_a: Any, **_kw: Any) -> None:
        pass


class FakeInference:
    """Returns the next canned list (fresh EncodedSymbol objects) per predict."""

    def __init__(self) -> None:
        self.queue: list[list[dict[str, str]]] = []
        self.calls: list[list[dict[str, str]]] = []

    def predict(self, _img: Any) -> Any:
        from homr.transformer.vocabulary import EncodedSymbol

        canned = self.queue.pop(0)
        self.calls.append(canned)
        return [EncodedSymbol(**d) for d in canned]


class SymGen:
    def __init__(self, rng: random.Random) -> None:
        from homr.transformer.vocabulary import Vocabulary

        self.rng = rng
        # "wild" cases draw random tuples / odd durations (~5% / 12% per symbol);
        # the other cases stay musically plausible so most of them reach the XML.
        self.wild = False
        v = Vocabulary()
        self.v = v
        self.rhythm = list(v.rhythm)
        self.pitch = list(v.pitch)
        self.lift = list(v.lift)
        self.artic = list(v.articulation)
        self.position = list(v.position)
        self.real_pitch = [p for p in self.pitch if p not in (".", "_")]
        self.real_lift = [x for x in self.lift if x != "."]
        self.real_artic = [a for a in self.artic if a not in (".", "_")]
        self.clefs = [r for r in self.rhythm if r.startswith("clef")]
        self.keys = [r for r in self.rhythm if r.startswith("keySignature")]
        self.times = [r for r in self.rhythm if r.startswith("timeSignature")]
        self.bars = [
            "barline", "doublebarline", "bolddoublebarline",
            "repeatStart", "repeatEnd", "repeatEndStart",
            "voltaStart", "voltaStop", "voltaDiscontinue",
        ]  # fmt: skip
        self.notes = [r for r in self.rhythm if r.startswith("note_")]
        self.rests = [r for r in self.rhythm if r.startswith("rest_") and not r.endswith("m")]
        ok_base = {"0", "1", "2", "4", "8", "16", "32", "64", "128", "3", "6", "12", "24", "48"}

        def tame_of(pool: list[str]) -> list[str]:
            import re

            pow2 = {"0", "1", "2", "4", "8", "16", "32", "64", "128"}
            res = []
            for r in pool:
                m = re.match(r"(note|rest)_(\d+)", r)
                if not m or m[2] not in ok_base:
                    continue
                if "G" in r and m[2] not in pow2:  # homr KeyErrors on non-power-of-2 grace
                    continue
                res.append(r)
            return res

        self.tame_notes = tame_of(self.notes)
        self.tame_rests = tame_of(self.rests)
        self.multirests =[r for r in self.rhythm if r.startswith("rest_") and r.endswith("m")]

    def pick_dur(self, pool: list[str], tame: list[str]) -> str:
        # most draws avoid durations homr's generator is known to KeyError on
        return self.rng.choice(pool if self.wild and self.rng.random() < 0.12 else tame)

    def mk(self, rhythm: str, pitch: str = ".", lift: str = ".", art: str = ".", pos: str = ".") -> dict[str, str]:
        return {"rhythm": rhythm, "pitch": pitch, "lift": lift, "articulation": art, "position": pos}

    def pos(self, grand: bool) -> str:
        r = self.rng
        if grand:
            return "upper" if r.random() < 0.55 else "lower"
        return "upper" if r.random() < 0.93 else "lower"

    def clef(self, grand: bool, position: str | None = None) -> dict[str, str]:
        return self.mk(self.rng.choice(self.clefs), "_", "_", "_", position or self.pos(grand))

    def note(self, grand: bool) -> dict[str, str]:
        r = self.rng
        lift = "_" if r.random() < 0.7 else r.choice(self.real_lift)
        art = "_" if r.random() < 0.85 else r.choice(self.real_artic)
        return self.mk(self.pick_dur(self.notes, self.tame_notes), r.choice(self.real_pitch), lift, art, self.pos(grand))

    def rest(self, grand: bool) -> dict[str, str]:
        r = self.rng
        if r.random() < 0.1:
            return self.mk(r.choice(self.multirests))
        return self.mk(self.pick_dur(self.rests, self.tame_rests), "_", "_", "_", self.pos(grand))

    def random_tuple(self) -> dict[str, str]:
        r = self.rng
        return self.mk(
            r.choice(self.rhythm), r.choice(self.pitch), r.choice(self.lift),
            r.choice(self.artic), r.choice(self.position),
        )  # fmt: skip

    def staff(self, grand: bool, mode: str = "normal") -> list[dict[str, str]]:
        r = self.rng
        if mode == "empty":
            return []
        if mode == "lower_only":
            n = r.randint(1, 8)
            out = []
            for _ in range(n):
                s = self.note(True)
                s["position"] = "lower"
                out.append(s)
            return out
        n = r.randint(0, 60)
        out: list[dict[str, str]] = []
        if r.random() < 0.7:
            out.append(self.clef(grand, "upper"))
            if grand and r.random() < 0.7:
                out.append(self.clef(grand, "lower"))
            if r.random() < 0.7:
                out.append(self.mk(r.choice(self.keys)))
            if r.random() < 0.7:
                out.append(self.mk(r.choice(self.times)))
        while len(out) < n:
            x = r.random()
            if x < 0.05 and self.wild:
                out.append(self.random_tuple())
            elif x < 0.05:
                out.append(self.note(grand))
            elif x < 0.40:
                out.append(self.note(grand))
            elif x < 0.55:
                out.append(self.note(grand))
                out.append(self.mk("chord"))
                out.append(self.note(grand))
            elif x < 0.65:
                out.append(self.rest(grand))
            elif x < 0.80:
                out.append(self.mk(r.choice(self.bars)))
            elif x < 0.85:
                out.append(self.mk("tieSlur"))
            elif x < 0.88:
                out.append(self.clef(grand))
            elif x < 0.92:
                out.append(self.mk(r.choice(self.keys)))
            elif x < 0.96:
                out.append(self.mk(r.choice(self.times)))
            else:
                out.append(self.mk("chord"))
        return out[: max(n, 0)] if r.random() < 0.9 else out


def run_fuzz(args: argparse.Namespace) -> int:
    import onnxruntime as ort

    ort.set_default_logger_severity(3)

    import homr.staff_parsing as sp
    import homr.staff_parsing_tromr as tromr
    from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
    from homr.transformer.vocabulary import EncodedSymbol

    root = Path(args.fuzz).resolve()
    root.mkdir(parents=True, exist_ok=True)
    load_export_vocab()(root)

    sp.StaffRegions = DummyRegions  # type: ignore[assignment]
    sp.prepare_staff_image = lambda debug, index, staff, image, regions: (None, staff)  # type: ignore[assignment]
    fake_inf = FakeInference()
    tromr.inference = fake_inf  # type: ignore[assignment]

    rng = random.Random(args.seed)
    gen = SymGen(rng)
    titles = ["", "Song", "a<b&\"c' ü"]
    stats: dict[str, Any] = {"cases": 0, "ok": 0, "errors": {}}
    messages: dict[str, str] = {}

    for n in range(args.cases):
        k_sys = rng.randint(1, 4)
        n_voices = rng.randint(1, 3)
        grand_pattern = [rng.random() < 0.4 for _ in range(n_voices)]
        systems = [
            FakeMulti(
                [FakeStaff(grand_pattern[v] if rng.random() < 0.9 else rng.random() < 0.5, s * 10 + v) for v in range(n_voices)]
            )
            for s in range(k_sys)
        ]
        title = rng.choice(titles)
        special = rng.random()
        canned: list[list[dict[str, str]]] = []
        gen.wild = rng.random() < 0.4
        for v in range(n_voices):
            for s in range(k_sys):
                st = systems[s].staffs[v]
                if special < 0.08:
                    mode = "empty" if rng.random() < 0.6 else "normal"
                elif special < 0.16 and not st.is_grandstaff:
                    mode = "lower_only" if rng.random() < 0.6 else "normal"
                else:
                    mode = "empty" if rng.random() < 0.04 else "normal"
                canned.append(gen.staff(st.is_grandstaff, mode))
        fake_inf.queue = list(canned)
        fake_inf.calls = []

        case: dict[str, Any] = {
            "seed": args.seed,
            "case": n,
            "systems": [
                {"staffs": [{"isGrandstaff": bool(s.is_grandstaff)} for s in m.staffs]}
                for m in systems
            ],
            "numVoices": n_voices,
            "title": title,
            "calls": [
                {"index": i, "voice": i // k_sys, "system": i % k_sys, "raw": c}
                for i, c in enumerate(canned)
            ],
        }
        err: str | None = None
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            try:
                result = sp.parse_staffs(FakeDebug(), systems, None, None)  # type: ignore[arg-type]
                case["parseStaffsResult"] = [syms_json(v) for v in result]
                el = generate_xml(XmlGeneratorArguments(None, None, None), result, title)
                case["xml"] = el.to_string()
            except BaseException as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
        if err:
            case["error"] = err
            name = err.split(":", 1)[0]
            stats["errors"][name] = stats["errors"].get(name, 0) + 1
            messages.setdefault(name, err)
        else:
            stats["ok"] += 1
        stats["cases"] += 1
        (root / f"case_{n:04d}.json").write_text(
            json.dumps(case, indent=1, ensure_ascii=False), encoding="utf-8"
        )

    stats["sampleErrorMessages"] = messages
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    _ = EncodedSymbol
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?")
    ap.add_argument("out_dir", nargs="?")
    ap.add_argument("--with-title", action="store_true", help="keep homr's title OCR")
    ap.add_argument("--fuzz", metavar="OUTDIR", help="fuzz mode: output dir")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cases", type=int, default=300)
    args = ap.parse_args()
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    if args.fuzz:
        sys.exit(run_fuzz(args))
    if not args.image or not args.out_dir:
        ap.error("usage: <image> <outDir> | --fuzz <outDir>")
    sys.exit(run_image(args))


if __name__ == "__main__":
    main()
