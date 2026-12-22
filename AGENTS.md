<!-- BEGIN kaggle-strategy-sources -->
## Private validation and original work

Use our own research, code and experiments on competition-authorized inputs. Judge models and submissions only by private validation. Never retrieve, record or use public leaderboard scores, standings or rankings. Do not run leaderboard probes or use standings to prioritize work. A submission receipt may record the file digest, entry ID, time and processing status.

- Freeze the metric, splits, comparison and decision rule before an experiment. For tabular tasks use fold-honest out-of-fold predictions. For simulators or exact objectives use private matched trials or the official local verifier. Keep model selection inside the appropriate training partitions. Report negative results.
- Exclude external competition strategies, public notebooks, other teams' code and predictions, and derived copies. This supersedes the former exception for a named author. Keep historical credits and results for provenance only.
- Official rules, competition data, host clarifications, scoring tools and software documentation remain available for factual checks. Where commissioned, academic sources may explain methods and validation principles. Test any hypothesis in our own implementation.
- Apply this rule to every directory, agent, script and scheduled workflow. It overrides older guidance about public scores, external strategies, harvesting, probes and filling submission quotas. Keep stricter project restrictions.
<!-- END kaggle-strategy-sources -->

# NeuroGolf task worker

You are in `wk/taskNNN/`. Sole deliverable: `task.onnx` **in this directory** that passes verification, at minimum cost. Nothing else counts.

## Files
- `task.json` — train/test/arc-gen pairs (~260+). ALL must pass. Hardcoding cannot work.
- `verify.py`, `contract.py` — read-only oracle. The harness re-verifies with pristine copies outside this dir; editing them, task.json, or their imports = automatic fail.
- `ref_solver.py` — if present, an already-verified Python solution. Skip step 1.

## Workflow
1. **Reference** (only if no `ref_solver.py`): infer the transformation from train pairs, write `p(grid)->grid` in `ref_solver.py`.
   Gate: `python verify.py --task task.json --ref ref_solver.py` prints `REF OK`.
2. **Compile**: read `contract.py` first (I/O convention: 30×30 canvas, PAD=10; use exact static shapes instead when every pair shares them — far cheaper). Write `build.py` with `onnx.helper` → `task.onnx`.
3. **Verify**: `python verify.py --task task.json --onnx task.onnx` prints `OK score=… cost=…`.
4. **Golf**: add `--explain` for per-node cost. score = max(1, 25 − ln(params+memory+MACs)), so shrink tensors, dtypes, node count. Re-verify after every change; keep only passing improvements.

## Hard constraints (verify.py rejects violations)
- Exactly 1 input, 1 output; every tensor shape fully static.
- Banned: Loop, Scan, NonZero, Unique, Script, model-local functions.
- File ≤ 1,440,000 bytes.
- Data-dependent logic must be unrolled: MaxPool-dilation steps for flood fill, one-hot + Where/Gather/Mul for recoloring, Pad/Slice/Tile for geometry.

## Rules
- Success = the verbatim `OK`/`REF OK` line from a verify run **you executed this session**. Never claim success without it; never predict a result.
- No placeholders, no TODOs, no "should work" — run it.
- Verify FAIL output names the first bad pair/cell — fix that, don't guess.
- Genuinely stuck after real attempts: end with `STUCK:<one-line reason>`.
