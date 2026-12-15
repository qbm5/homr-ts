#!/usr/bin/env python
"""Derive decoder_loop.onnx from homr's decoder.onnx (ONNX Loop wrapper).

WHAT
  Wraps the UNCHANGED homr transformer decoder graph in an ONNX `Loop` so that
  K greedy-decoding steps (up to all 608) run inside ONE session.run, with the
  32 KV-cache tensors staying inside the runtime instead of being marshalled
  in/out on every step.  The 47 MB of initializers are copied verbatim (raw
  bytes; the few used only by the dead `attention` branch are dropped); only
  the graph structure around them is rewritten.  The surgery uses
  a minimal protobuf wire-format reader/writer from the Python standard library
  only (no `onnx` package).  numpy/onnxruntime are imported only for --check.

WHY
  Per step the stock decoder marshals 32 cache tensors in and out; 16 of them
  are cross-attention caches [1,8,S+step,64] (S~1300, ~42 MB per step).  That
  copy dominates the cost in the JS runtimes (onnxruntime-web / node).

HOW TO REPRODUCE
  python optimize_homr_decoder.py <decoder.onnx> <decoder_loop.onnx>
  python optimize_homr_decoder.py <decoder.onnx> <decoder_loop.onnx> --check <spikeDump>
  The input must have sha256 fb678135e00c5777071f04906e178019a80fb42bb3d4210b859604e3368f1739
  (47,384,924 bytes); anything else is refused.  Output is byte-deterministic
  (no timestamps / randomness) and is written to a temp file then renamed.
  <spikeDump> is a directory holding test1/ test2/ ... each with meta.json and
  staff_NN.encoder.f32 (raw float32 [1,S,512] encoder output).

This script is AGPL-3.0.  The derived model is adapted from the homr model
weights (https://github.com/liebharc/homr), which are licensed under
CC BY-SA 4.0, and is CC BY-SA 4.0 as well; see NOTICE.md for the credit line.

I/O CONTRACT of decoder_loop.onnx
  Inputs
    in_rhythms, in_pitchs, in_lifts, in_articulations : int64 [1,1]
        tokens fed to the first iteration (start: rhythm=1 BOS, others 0).
    in_context : float [1,'ctx_len',512]
        full encoder output for a run starting at step 0; for a continuation
        run the caller passes the [1,1,512] first frame (= final_context).
    start_step : int64 [1]      step index of the first iteration
                                (cache_len of iteration i = start_step + i).
    max_steps  : int64 scalar   Loop trip count M.
    in_cache0..in_cache31 : float [1,8,'in_len_<i>',64]
        step 0: empty [1,8,0,64]; continuation: previous final_cache<i>.
  Outputs
    tokens : int64 [n,5]   one row per executed iteration, columns
        [rhythm, pitch, lift, articulation, position] (argmax of out_rhythms,
        out_pitchs, out_lifts, out_articulations, out_positions).  The EOS
        iteration (rhythm == 2) is included as the LAST row; caller drops it.
        Iteration stops after the EOS row or after max_steps rows.
    final_rhythms, final_pitchs, final_lifts, final_articulations : int64 [1,1]
    final_context : float [1,1,512]
    final_cache0..final_cache31 : float [1,8,'out_len_<i>',64]
        final loop-carried values, to be fed back as in_* for a next run
        (with start_step += n).
"""
import hashlib
import os
import struct
import sys

PINNED_SHA256 = "fb678135e00c5777071f04906e178019a80fb42bb3d4210b859604e3368f1739"
PINNED_SIZE = 47384924
EOS = 2
NCACHE = 32
P = "p1b_"

# ----------------------------------------------------------------- protobuf --


def rd_varint(buf, pos):
    shift = 0
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not b & 0x80:
            return val, pos
        shift += 7


def parse(buf):
    """-> list of (field, wiretype, value, raw_span). value: int | bytes."""
    out = []
    pos = 0
    n = len(buf)
    while pos < n:
        start = pos
        tag, pos = rd_varint(buf, pos)
        f, wt = tag >> 3, tag & 7
        if wt == 0:
            v, pos = rd_varint(buf, pos)
        elif wt == 2:
            ln, pos = rd_varint(buf, pos)
            v = bytes(buf[pos:pos + ln])
            pos += ln
        elif wt == 1:
            v = bytes(buf[pos:pos + 8])
            pos += 8
        elif wt == 5:
            v = bytes(buf[pos:pos + 4])
            pos += 4
        else:
            raise ValueError("unsupported wire type %d" % wt)
        out.append((f, wt, v, bytes(buf[start:pos])))
    return out


def enc_varint(v):
    if v < 0:
        v += 1 << 64
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def f_varint(f, v):
    return enc_varint(f << 3) + enc_varint(v)


def f_bytes(f, b):
    return enc_varint((f << 3) | 2) + enc_varint(len(b)) + b


def f_str(f, s):
    return f_bytes(f, s.encode("utf-8"))


def getstr(fields, f):
    for ff, wt, v, _ in fields:
        if ff == f and wt == 2:
            return v.decode("utf-8")
    return None


def getall(fields, f):
    return [v for ff, wt, v, _ in fields if ff == f]


# ONNX data types
FLOAT, INT64, BOOL = 1, 7, 9


def tensor_proto(name, dtype, dims, raw):
    b = b"".join(f_varint(1, d) for d in dims)
    b += f_varint(2, dtype) + f_str(8, name) + f_bytes(9, raw)
    return b


def value_info(name, elem, dims):
    """dims: list of int | str (dim_param)."""
    d = b""
    for x in dims:
        d += f_bytes(1, f_varint(1, x) if isinstance(x, int) else f_str(2, x))
    tt = f_varint(1, elem) + f_bytes(2, d)  # shape always present (scalar: empty)
    return f_str(1, name) + f_bytes(2, f_bytes(1, tt))


def attr_int(name, v):
    return f_str(1, name) + f_varint(3, v) + f_varint(20, 2)


def attr_ints(name, vs):
    return f_str(1, name) + b"".join(f_varint(8, v) for v in vs) + f_varint(20, 7)


def attr_graph(name, g):
    return f_str(1, name) + f_bytes(6, g) + f_varint(20, 5)


def node(op, inputs, outputs, name, attrs=(), domain=None):
    b = b"".join(f_str(1, i) for i in inputs)
    b += b"".join(f_str(2, o) for o in outputs)
    b += f_str(3, name) + f_str(4, op)
    b += b"".join(f_bytes(5, a) for a in attrs)
    if domain:
        b += f_str(7, domain)
    return b


def i64(vals):
    return struct.pack("<%dq" % len(vals), *vals)


# ------------------------------------------------------------------ surgery --


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(src_bytes):
    model = parse(src_bytes)
    graph_raw = [v for f, wt, v, _ in model if f == 7][0]
    g = parse(graph_raw)

    nodes_raw = getall(g, 1)
    inits_raw = getall(g, 5)
    inputs_raw = getall(g, 11)
    outputs_raw = getall(g, 12)
    value_info_raw = getall(g, 13)
    other_graph_fields = [x for x in g if x[0] not in (1, 2, 5, 10, 11, 12, 13)]
    assert not other_graph_fields, "unexpected graph fields %s" % [x[0] for x in other_graph_fields]

    opsets = {}
    for v in getall(model, 8):
        o = parse(v)
        opsets[getstr(o, 1) or ""] = [x for x in o if x[0] == 2][0][2]
    print("opset_import:", opsets)
    assert opsets.get("", 0) >= 13, "need default opset >= 13"

    # --- decode nodes
    def subgraph_refs(graph_bytes):
        """All names consumed by nodes of a subgraph (recursively); conservative
        superset of its implicit outer-scope inputs, used only for DCE."""
        refs = set()
        for nraw in getall(parse(graph_bytes), 1):
            nf2 = parse(nraw)
            refs.update(s.decode() for s in getall(nf2, 1))
            for ff2, wt2, v2, _ in nf2:
                if ff2 == 5:
                    for x in parse(v2):
                        if x[0] == 6:
                            refs |= subgraph_refs(x[2])
        return refs

    nodes = []
    for raw in nodes_raw:
        nf = parse(raw)
        implicit = set()
        for ff, wt, v, _ in nf:
            if ff == 5:
                for x in parse(v):
                    if x[0] == 6:  # AttributeProto.g (If branches etc.)
                        implicit |= subgraph_refs(x[2])
                    assert x[0] != 11, "graphs[] attribute not supported"
        nodes.append({
            "raw": raw,
            "in": [s.decode() for s in getall(nf, 1)],
            "implicit": implicit,
            "out": [s.decode() for s in getall(nf, 2)],
            "op": getstr(nf, 4),
            "name": getstr(nf, 3),
        })
    init_names = [getstr(parse(r), 8) for r in inits_raw]
    in_names = [getstr(parse(r), 1) for r in inputs_raw]
    out_names = [getstr(parse(r), 1) for r in outputs_raw]
    print("original: %d nodes, %d initializers, inputs=%d outputs=%d"
          % (len(nodes), len(inits_raw), len(in_names), len(out_names)))

    expect_in = ["rhythms", "pitchs", "lifts", "articulations", "context", "cache_len"] + \
        ["cache_in%d" % i for i in range(NCACHE)]
    assert in_names == expect_in, in_names
    heads = ["out_rhythms", "out_pitchs", "out_lifts", "out_articulations", "out_positions"]
    cache_outs = ["cache_out%d" % i for i in range(NCACHE)]
    for n in heads + cache_outs + ["attention"]:
        assert n in out_names, n
    assert not set(in_names) & set(init_names), "initializer also listed as input"

    # --- dead-code elimination
    needed = set(heads + cache_outs)
    producer = {}
    for idx, nd in enumerate(nodes):
        for o in nd["out"]:
            if not o:  # omitted optional output
                continue
            assert o not in producer, "duplicate producer " + o
            producer[o] = idx
    keep = set()
    stack = list(needed)
    while stack:
        t = stack.pop()
        idx = producer.get(t)
        if idx is None or idx in keep:
            continue
        keep.add(idx)
        stack.extend(i for i in list(nodes[idx]["in"]) + sorted(nodes[idx]["implicit"]) if i)
    kept = [nodes[i] for i in sorted(keep)]
    removed = len(nodes) - len(kept)
    print("DCE: removed %d of %d nodes (kept %d)" % (removed, len(nodes), len(kept)))

    # --- name bookkeeping
    existing = set(in_names) | set(out_names) | set(init_names)
    for nd in nodes:
        existing.update(nd["in"])
        existing.update(nd["out"])
        if nd["name"]:
            existing.add(nd["name"])
    for vi in value_info_raw:
        existing.add(getstr(parse(vi), 1))

    new_names = []

    def nn(s):
        new_names.append(s)
        return s

    # outer graph
    o_in = ["in_rhythms", "in_pitchs", "in_lifts", "in_articulations"]
    o_ctx, o_start, o_max = "in_context", "start_step", "max_steps"
    o_cache = ["in_cache%d" % i for i in range(NCACHE)]
    o_fin = ["final_rhythms", "final_pitchs", "final_lifts", "final_articulations"]
    o_fin_ctx = "final_context"
    o_fin_cache = ["final_cache%d" % i for i in range(NCACHE)]
    for s in o_in + [o_ctx, o_start, o_max, "tokens", o_fin_ctx] + o_cache + o_fin + o_fin_cache:
        nn(s)
    ctx_first = nn(P + "context_first")
    c_zero, c_one, c_ax1 = nn(P + "c_starts"), nn(P + "c_ends"), nn(P + "c_axes")
    c_true = nn(P + "c_true")
    c_eos, c_shape1, c_shape0, c_shape5 = nn(P + "c_eos"), nn(P + "c_shape1"), nn(P + "c_shape0"), nn(P + "c_shape5")
    # body
    b_iter, b_cond_in, b_cond_out = nn(P + "iter"), nn(P + "cond_in"), nn(P + "cond_out")
    b_iter_add = nn(P + "iter_plus_start")
    b_next = [nn(P + "next_" + h) for h in ("rhythms", "pitchs", "lifts", "articulations")]
    b_pos = nn(P + "argmax_positions")
    b_ctx_out = nn(P + "context_out")
    b_cat, b_row = nn(P + "tokens_cat"), nn(P + "tokens_row")
    b_eq, b_ne = nn(P + "is_eos"), nn(P + "not_eos")
    b_ne_s = nn(P + "not_eos_scalar")
    # unique names + no collisions with the original model
    assert len(set(new_names)) == len(new_names), "duplicate new names"
    clash = set(new_names) & existing
    assert not clash, "name collision with model: %s" % sorted(clash)

    # --- body graph
    body_nodes = []
    # cache_len = Reshape(Add(iter, start_step), [1])
    body_nodes.append(node("Add", [b_iter, o_start], [b_iter_add], nn(P + "n_add")))
    body_nodes.append(node("Reshape", [b_iter_add, c_shape1], ["cache_len"], nn(P + "n_cache_len")))
    assert "cache_len" in expect_in
    body_raw_nodes = [body_nodes[0], body_nodes[1]] + [nd["raw"] for nd in kept]
    argmax_in = ["out_rhythms", "out_pitchs", "out_lifts", "out_articulations"]
    for k, (src, dst) in enumerate(zip(argmax_in, b_next)):
        body_raw_nodes.append(node("ArgMax", [src], [dst], nn(P + "n_argmax%d" % k),
                                   [attr_int("axis", -1), attr_int("keepdims", 0),
                                    attr_int("select_last_index", 0)]))
    body_raw_nodes.append(node("ArgMax", ["out_positions"], [b_pos], nn(P + "n_argmax_pos"),
                               [attr_int("axis", -1), attr_int("keepdims", 0),
                                attr_int("select_last_index", 0)]))
    body_raw_nodes.append(node("Equal", [b_next[0], c_eos], [b_eq], nn(P + "n_eq")))
    body_raw_nodes.append(node("Not", [b_eq], [b_ne], nn(P + "n_not")))
    body_raw_nodes.append(node("Reshape", [b_ne, c_shape0], [b_cond_out], nn(P + "n_cond")))
    body_raw_nodes.append(node("Concat", b_next + [b_pos], [b_cat], nn(P + "n_cat"),
                               [attr_int("axis", 1)]))
    body_raw_nodes.append(node("Reshape", [b_cat, c_shape5], [b_row], nn(P + "n_row")))
    body_raw_nodes.append(node("Identity", [ctx_first], [b_ctx_out], nn(P + "n_ctx")))
    assert len(set(new_names)) == len(new_names)
    assert not set(new_names) & existing

    body_in_vi = [
        value_info(b_iter, INT64, []),
        value_info(b_cond_in, BOOL, []),
    ]
    for nme in ["rhythms", "pitchs", "lifts", "articulations"]:
        body_in_vi.append(value_info(nme, INT64, [1, 1]))
    body_in_vi.append(value_info("context", FLOAT, [1, P + "ctx_len", 512]))
    for i in range(NCACHE):
        body_in_vi.append(value_info("cache_in%d" % i, FLOAT, [1, 8, P + "len_in_%d" % i, 64]))
    body_out_vi = [value_info(b_cond_out, BOOL, [])]
    for nme in b_next:
        body_out_vi.append(value_info(nme, INT64, [1, 1]))
    body_out_vi.append(value_info(b_ctx_out, FLOAT, [1, 1, 512]))
    for i in range(NCACHE):
        body_out_vi.append(value_info("cache_out%d" % i, FLOAT, [1, 8, P + "len_out_%d" % i, 64]))
    body_out_vi.append(value_info(b_row, INT64, [5]))

    body_io_names = {getstr(parse(v), 1) for v in body_in_vi + body_out_vi}
    kept_outs = {o for nd in kept for o in nd["out"]}
    kept_vi = []
    for vi in value_info_raw:
        nme = getstr(parse(vi), 1)
        if nme in body_io_names or nme not in kept_outs:
            continue
        kept_vi.append(vi)

    # body value names must not shadow outer-scope names
    outer_names = set(init_names)
    outer_names |= set(o_in + [o_ctx, o_start, o_max] + o_cache + [ctx_first,
                       c_zero, c_one, c_ax1, c_true, c_eos, c_shape1, c_shape0, c_shape5])
    outer_names |= {"tokens", o_fin_ctx} | set(o_fin) | set(o_fin_cache)
    body_names = set(getstr(parse(v), 1) for v in body_in_vi)
    for r in body_raw_nodes:
        body_names.update(s.decode() for s in getall(parse(r), 2))
    shadow = body_names & outer_names
    assert not shadow, "body shadows outer names: %s" % sorted(shadow)

    body = b"".join(f_bytes(1, r) for r in body_raw_nodes)
    body += f_str(2, P + "decoder_step_body")
    body += b"".join(f_bytes(11, v) for v in body_in_vi)
    body += b"".join(f_bytes(12, v) for v in body_out_vi)
    body += b"".join(f_bytes(13, v) for v in kept_vi)

    # --- outer graph
    outer_nodes = [
        node("Slice", [o_ctx, c_zero, c_one, c_ax1], [ctx_first], nn(P + "n_ctx_first")),
    ]
    loop_in = [o_max, c_true] + o_in + [o_ctx] + o_cache
    loop_out = o_fin + [o_fin_ctx] + o_fin_cache + ["tokens"]
    outer_nodes.append(node("Loop", loop_in, loop_out, nn(P + "n_loop"),
                            [attr_graph("body", body)]))

    new_inits = [
        tensor_proto(c_zero, INT64, [1], i64([0])),
        tensor_proto(c_one, INT64, [1], i64([1])),
        tensor_proto(c_ax1, INT64, [1], i64([1])),
        tensor_proto(c_true, BOOL, [], b"\x01"),
        tensor_proto(c_eos, INT64, [], i64([EOS])),
        tensor_proto(c_shape1, INT64, [1], i64([1])),
        tensor_proto(c_shape0, INT64, [0], b""),
        tensor_proto(c_shape5, INT64, [1], i64([5])),
    ]

    o_inputs = [value_info(n, INT64, [1, 1]) for n in o_in]
    o_inputs.append(value_info(o_ctx, FLOAT, [1, "ctx_len", 512]))
    o_inputs.append(value_info(o_start, INT64, [1]))
    o_inputs.append(value_info(o_max, INT64, []))
    for i in range(NCACHE):
        o_inputs.append(value_info(o_cache[i], FLOAT, [1, 8, "in_len_%d" % i, 64]))
    o_outputs = [value_info("tokens", INT64, ["n", 5])]
    o_outputs += [value_info(n, INT64, [1, 1]) for n in o_fin]
    o_outputs.append(value_info(o_fin_ctx, FLOAT, [1, 1, 512]))
    for i in range(NCACHE):
        o_outputs.append(value_info(o_fin_cache[i], FLOAT, [1, 8, "out_len_%d" % i, 64]))

    go = b"".join(f_bytes(1, n) for n in outer_nodes)
    go += f_str(2, P + "decoder_loop")
    # Initializers: verbatim bytes, original order; those only the DCE'd
    # nodes used (the `attention` branch) are dropped, otherwise onnxruntime
    # logs a "Removing initializer ..." warning per name at every session create.
    used = set()
    for nd in kept:
        used.update(nd["in"])
        used.update(nd["implicit"])
    kept_inits = [t for t, nm in zip(inits_raw, init_names) if nm in used]
    print("initializers: kept %d of %d (dropped %d used only by removed nodes)"
          % (len(kept_inits), len(inits_raw), len(inits_raw) - len(kept_inits)))
    go += b"".join(f_bytes(5, t) for t in kept_inits)  # verbatim
    go += b"".join(f_bytes(5, t) for t in new_inits)
    go += b"".join(f_bytes(11, v) for v in o_inputs)
    go += b"".join(f_bytes(12, v) for v in o_outputs)

    # --- model: copy every field raw except graph
    out = bytearray()
    for f, wt, v, raw in model:
        if f == 7:
            out += f_bytes(7, go)
        else:
            out += raw
    return bytes(out), removed


def write_atomic(path, data):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


# -------------------------------------------------------------------- check --


def check(orig_path, loop_path, dump):
    import json
    import numpy as np
    import onnxruntime as ort

    MAXS = 608
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s_orig = ort.InferenceSession(orig_path, so, providers=["CPUExecutionProvider"])
    s_loop = ort.InferenceSession(loop_path, so, providers=["CPUExecutionProvider"])
    print("decoder_loop.onnx inputs:")
    for i in s_loop.get_inputs():
        if i.name.startswith("in_cache") and i.name not in ("in_cache0", "in_cache31"):
            continue
        print("  %-20s %-8s %s" % (i.name, i.type, i.shape))
    print("decoder_loop.onnx outputs:")
    for o in s_loop.get_outputs():
        if o.name.startswith("final_cache") and o.name not in ("final_cache0", "final_cache31"):
            continue
        print("  %-20s %-8s %s" % (o.name, o.type, o.shape))

    names_out = [o.name for o in s_orig.get_outputs()]
    assert names_out[:6] == ["out_rhythms", "out_pitchs", "out_lifts", "out_positions",
                             "out_articulations", "attention"], names_out

    def run_orig(ctx):
        cache = [np.zeros((1, 8, 0, 64), np.float32) for _ in range(NCACHE)]
        rh, pi, li, ar = (np.array([[v]], np.int64) for v in (1, 0, 0, 0))
        rows = []
        for step in range(MAXS):
            feed = {"rhythms": rh, "pitchs": pi, "lifts": li, "articulations": ar,
                    "context": ctx if step == 0 else ctx[:, :1],
                    "cache_len": np.array([step], np.int64)}
            for i in range(NCACHE):
                feed["cache_in%d" % i] = cache[i]
            outs = s_orig.run(None, feed)
            d = dict(zip(names_out[:6], outs[:6]))
            cache = outs[6:]
            am = lambda k: int(d[k][:, -1, :].argmax())
            r, p, l, a, pos = (am("out_rhythms"), am("out_pitchs"), am("out_lifts"),
                               am("out_articulations"), am("out_positions"))
            rows.append([r, p, l, a, pos])
            if r == EOS:
                break
            rh, pi, li, ar = (np.array([[v]], np.int64) for v in (r, p, l, a))
        return np.array(rows, np.int64)

    def loop_feed(rh, pi, li, ar, ctx, start, m, cache):
        feed = {"in_rhythms": rh, "in_pitchs": pi, "in_lifts": li, "in_articulations": ar,
                "in_context": ctx, "start_step": np.array([start], np.int64),
                "max_steps": np.array(m, np.int64)}
        for i in range(NCACHE):
            feed["in_cache%d" % i] = cache[i]
        return feed

    def run_loop_once(ctx):
        cache = [np.zeros((1, 8, 0, 64), np.float32) for _ in range(NCACHE)]
        z = np.zeros((1, 1), np.int64)
        outs = s_loop.run(["tokens"], loop_feed(np.array([[1]], np.int64), z, z, z, ctx, 0, MAXS, cache))
        return outs[0]

    def run_loop_chunks(ctx, k=7):
        cache = [np.zeros((1, 8, 0, 64), np.float32) for _ in range(NCACHE)]
        z = np.zeros((1, 1), np.int64)
        rh, pi, li, ar = np.array([[1]], np.int64), z, z, z
        rows = []
        done = 0
        names = ["tokens", "final_rhythms", "final_pitchs", "final_lifts", "final_articulations",
                 "final_context"] + ["final_cache%d" % i for i in range(NCACHE)]
        while done < MAXS:
            m = min(k, MAXS - done)
            o = s_loop.run(names, loop_feed(rh, pi, li, ar, ctx, done, m, cache))
            t = o[0]
            assert t.shape[0] >= 1, "empty chunk"
            rows.append(t)
            done += t.shape[0]
            if t[-1, 0] == EOS:
                break
            rh, pi, li, ar, ctx = o[1], o[2], o[3], o[4], o[5]
            cache = o[6:]
        return np.concatenate(rows, axis=0)

    ok_all = True
    print("\n%-14s %6s %6s %10s %10s %s" % ("staff", "steps", "metaN", "loop-once", "chunks(7)", "ends"))
    for test in ("test1", "test2"):
        d = os.path.join(dump, test)
        meta = json.load(open(os.path.join(d, "meta.json")))
        for st in meta["staffs"]:
            enc = np.fromfile(os.path.join(d, st["encoderFile"]), np.float32).reshape(st["encoderShape"])
            a = run_orig(enc)
            b = run_loop_once(enc)
            c = run_loop_chunks(enc)
            same_b = a.shape == b.shape and bool((a == b).all())
            same_c = a.shape == c.shape and bool((a == c).all())
            eos = bool(a[-1, 0] == EOS)
            meta_ok = (st.get("numSteps") == a.shape[0]) if "numSteps" in st else True
            ok = same_b and same_c and (eos or a.shape[0] == MAXS)
            ok_all &= ok
            print("%-14s %6d %6s %10s %10s %s%s" % (
                "%s/%02d" % (test, st["index"]), a.shape[0], st.get("numSteps"),
                "yes" if same_b else "NO", "yes" if same_c else "NO",
                "EOS" if eos else "maxlen", "" if meta_ok else "  (meta numSteps differs)"))
    print("\nRESULT:", "all identical" if ok_all else "DIFFERENCES FOUND")
    return 0 if ok_all else 1


def main(argv):
    args = argv[1:]
    dump = None
    if "--check" in args:
        k = args.index("--check")
        dump = args[k + 1]
        del args[k:k + 2]
    if len(args) != 2:
        print(__doc__.split("HOW TO REPRODUCE")[1].split("The input")[0])
        return 2
    src, dst = args
    size = os.path.getsize(src)
    digest = sha256_of(src)
    if digest != PINNED_SHA256 or size != PINNED_SIZE:
        print("refusing: input sha256/size mismatch (%s, %d)" % (digest, size), file=sys.stderr)
        return 3
    with open(src, "rb") as fh:
        data = fh.read()
    out, removed = build(data)
    write_atomic(dst, out)
    print("wrote %s: %d bytes, sha256 %s (DCE removed %d nodes)"
          % (dst, len(out), hashlib.sha256(out).hexdigest(), removed))
    if dump:
        return check(src, dst, dump)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
