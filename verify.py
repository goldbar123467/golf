#!/usr/bin/env python3
"""NeuroGolf-2026 local verifier.

Usage:
  python3 verify.py --task task.json --ref ref_solver.py        # check a Python reference
  python3 verify.py --task task.json --onnx task.onnx [--json] [--explain]

ONNX mode enforces published comp constraints, then requires EXACT match on
EVERY pair in train + test + arc-gen, then reports cost & score:
    score = max(1, 25 - ln(cost)),  cost = params + memory + MACs   (proxy!)
Exit 0 => PASS (stdout line: 'OK score=.. cost=..' or JSON with --json).
Exit 1 => FAIL (stdout explains, including the first failing pair).

If a file named official_scorer.py sits next to this one and exposes
cost(path)->float, it is used instead of the proxy cost.
"""
import argparse, importlib.util, json, math, os, sys
import numpy as np

BANNED = {"Loop", "Scan", "NonZero", "Unique", "Script"}
MAX_BYTES = 1_440_000

def load_pairs(task_path):
    d = json.load(open(task_path))
    pairs = []
    for split in ("train", "test", "arc-gen"):
        for p in d.get(split, []):
            pairs.append((split, p["input"], p["output"]))
    return pairs

def grids_equal(a, b):
    return len(a) == len(b) and all(ra == rb for ra, rb in zip(a, b))

def diff_note(split, i, inp, want, got):
    def dim(g): return f"{len(g)}x{len(g[0]) if g else 0}"
    if got is None:
        return f"pair {split}[{i}] raised/None (input {dim(inp)}, expected out {dim(want)})"
    if (len(got), len(got[0]) if got else 0) != (len(want), len(want[0])):
        return (f"pair {split}[{i}]: wrong shape got {dim(got)} want {dim(want)} "
                f"(input {dim(inp)})")
    bad = [(r, c) for r in range(len(want)) for c in range(len(want[0]))
           if want[r][c] != got[r][c]][:5]
    return f"pair {split}[{i}]: {dim(want)}, first wrong cells (r,c,want,got): " + \
           ", ".join(f"({r},{c},{want[r][c]},{got[r][c]})" for r, c in bad)

# ---------------- reference (python) mode ----------------
def run_ref(ref_path, pairs):
    spec = importlib.util.spec_from_file_location("ref", ref_path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    fn = getattr(m, "p", None) or getattr(m, "solve", None)
    if fn is None:
        return False, "ref module must define p(grid) or solve(grid)"
    for i, (split, inp, want) in enumerate(pairs):
        try:
            got = fn([row[:] for row in inp])
            got = [list(map(int, r)) for r in got]
        except Exception as e:
            return False, f"{diff_note(split, i, inp, want, None)} err={e!r}"
        if not grids_equal(want, got):
            return False, diff_note(split, i, inp, want, got)
    return True, f"REF OK on {len(pairs)} pairs"

# ---------------- onnx mode ----------------
def np_dtype(elem_type):
    import onnx
    return onnx.helper.tensor_dtype_to_np_dtype(elem_type)

def static_dims(tp):
    d = tp.type.tensor_type.shape.dim
    out = []
    for x in d:
        if x.HasField("dim_value"):
            out.append(int(x.dim_value))
        else:
            return None
    return out

def check_constraints(model, path):
    errs = []
    sz = os.path.getsize(path)
    if sz > MAX_BYTES:
        errs.append(f"file {sz}B > {MAX_BYTES}B limit")
    if len(model.functions):
        errs.append("model uses local Functions (disallowed)")
    for n in model.graph.node:
        if n.op_type in BANNED:
            errs.append(f"banned op {n.op_type} (node {n.name or '?'})")
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        errs.append("model must have exactly 1 input and 1 output")
    for io in list(model.graph.input) + list(model.graph.output):
        if static_dims(io) is None:
            errs.append(f"non-static shape on {io.name}")
    return errs, sz

def proxy_cost(model):
    """params + memory(bytes of every tensor) + MACs. Best-effort static walk."""
    import onnx
    from onnx import shape_inference
    try:
        inferred = shape_inference.infer_shapes(model, data_prop=True)
    except Exception:
        inferred = model
    g = inferred.graph
    dt_size = {}
    def tinfo(vi):
        try:
            dims = static_dims(vi)
            if dims is None: return None
            et = vi.type.tensor_type.elem_type
            return int(np.prod(dims or [1])), np.dtype(np_dtype(et)).itemsize
        except Exception:
            return None
    shapes = {}   # name -> (elems, itemsize)
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        t = tinfo(vi)
        if t: shapes[vi.name] = t
    params = 0
    for init in g.initializer:
        e = int(np.prod(init.dims or [1]))
        params += e
        shapes[init.name] = (e, np.dtype(np_dtype(init.data_type)).itemsize)
    for n in g.node:                       # Constant nodes hold params too
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    e = int(np.prod(a.t.dims or [1]))
                    params += e
                    shapes[n.output[0]] = (e, np.dtype(np_dtype(a.t.data_type)).itemsize)
    unknown = sum(1 for n in g.node for o in n.output if o not in shapes)
    memory = sum(e * s for e, s in shapes.values())
    macs, per_node = 0, []
    for n in g.node:
        m = 0
        o = n.output[0] if n.output else None
        oe = shapes.get(o, (0, 0))[0]
        if n.op_type in ("MatMul", "Gemm"):
            a = shapes.get(n.input[0]); b = shapes.get(n.input[1]) if len(n.input) > 1 else None
            k = 0
            if a and b and oe:
                k = max(1, int(round((a[0] * b[0] / oe) ** 0.5))) if oe else 0
            m = oe * k
        elif n.op_type == "Conv":
            w = None
            for init in g.initializer:
                if len(n.input) > 1 and init.name == n.input[1]:
                    w = list(init.dims)
            kk = int(np.prod(w[1:])) if w else 9
            m = oe * kk
        elif n.op_type in ("Mul", "Div", "Pow", "Einsum"):
            m = oe
        macs += m
        per_node.append((m, n.op_type, n.name or (o or "?")))
    cost = max(1, params + memory + macs)
    return cost, dict(params=params, memory=memory, macs=macs,
                      unknown_shapes=unknown, per_node=per_node)

def official_cost(path):
    here = os.path.dirname(os.path.abspath(__file__))
    f = os.path.join(here, "official_scorer.py")
    if not os.path.exists(f): return None
    spec = importlib.util.spec_from_file_location("official_scorer", f)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return float(m.cost(path))

def run_onnx(path, pairs, explain=False):
    import onnx, onnxruntime as ort, contract
    model = onnx.load(path)
    onnx.checker.check_model(model)
    errs, sz = check_constraints(model, path)
    if errs:
        return False, "CONSTRAINT: " + "; ".join(errs), None
    so = ort.SessionOptions(); so.log_severity_level = 3
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [int(d) for d in inp.shape]
    dt = np.dtype(inp.type.replace("tensor(", "").replace(")", "")
                  .replace("float", "float32") if inp.type == "tensor(float)" else
                  {"tensor(int64)": "int64", "tensor(int32)": "int32",
                   "tensor(float)": "float32", "tensor(double)": "float64",
                   "tensor(float16)": "float16", "tensor(bool)": "bool",
                   "tensor(uint8)": "uint8", "tensor(int8)": "int8"}[inp.type])
    for i, (split, g_in, want) in enumerate(pairs):
        try:
            x = contract.pad_to(g_in, shape, dt)
            y = sess.run(None, {inp.name: x})[0]
            got = contract.unpad(y)
        except Exception as e:
            return False, f"{diff_note(split, i, g_in, want, None)} err={e!r}", None
        if not grids_equal(want, got):
            return False, diff_note(split, i, g_in, want, got), None
    oc = None
    try: oc = official_cost(path)
    except Exception as e: print(f"# official_scorer failed ({e!r}); using proxy", file=sys.stderr)
    cost, br = proxy_cost(model)
    if oc is not None: cost, src = oc, "official"
    else: src = "proxy"
    score = max(1.0, 25.0 - math.log(max(1.0, cost)))
    info = dict(score=round(score, 3), cost=int(cost), cost_source=src,
                bytes=sz, pairs=len(pairs), **{k: br[k] for k in
                ("params", "memory", "macs", "unknown_shapes")})
    if explain:
        top = sorted(br["per_node"], reverse=True)[:12]
        info["top_mac_nodes"] = [f"{m} MACs {t} {nm}" for m, t, nm in top if m]
    return True, info, cost

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--ref"); ap.add_argument("--onnx")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--explain", action="store_true")
    a = ap.parse_args()
    pairs = load_pairs(a.task)
    if a.ref:
        ok, msg = run_ref(a.ref, pairs)
        print(msg); sys.exit(0 if ok else 1)
    if a.onnx:
        if not os.path.exists(a.onnx):
            print("FAIL no task.onnx was produced in the working directory"); sys.exit(1)
        try:
            ok, info, _ = run_onnx(a.onnx, pairs, a.explain)
        except Exception as e:
            print(f"FAIL verifier exception: {e!r}"); sys.exit(1)
        if not ok:
            print("FAIL " + info); sys.exit(1)
        if a.json: print(json.dumps(info))
        else:
            print(f"OK score={info['score']} cost={info['cost']} ({info['cost_source']}) "
                  f"params={info['params']} mem={info['memory']} macs={info['macs']} "
                  f"bytes={info['bytes']} pairs={info['pairs']}")
            for line in info.get("top_mac_nodes", []): print("  " + line)
        sys.exit(0)
    ap.error("need --ref or --onnx")

if __name__ == "__main__":
    main()
