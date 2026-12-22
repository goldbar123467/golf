<!-- BEGIN kaggle-strategy-sources -->
## Kaggle strategy sources

Build original solutions from the competition data and our own experiments. The only external sources for competitive ideas are **Chris Deotte's own work** on [Kaggle](https://www.kaggle.com/cdeotte) and [GitHub](https://github.com/cdeotte). Verify authorship. A link, fork, comment by another author, or high score does not qualify.

- Use an allowed idea as a hypothesis. Record the exact URL or commit, implement it independently, and compare against our baseline on the same folds, seeds or official verifier. Report negative results too.
- Do not mine other notebooks, discussions, repositories, papers or leaderboards for strategies. Do not import or blend other competitors' code, predictions, model weights, agents, layouts, circuits or submission files, including through cached or repackaged artifacts.
- Official rules, data, scoring tools, host clarifications and software documentation remain available for factual and operational checks. If no permitted idea fits, investigate our own errors and run an ablation.
- This applies to every directory, agent, script and scheduled workflow. It supersedes older instructions to scan, harvest, fork or merge public solutions. Keep historical results and credits for provenance only. Preserve stricter project restrictions.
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
