# NeuroGolf-2026 codex harness

Loop that drives `codex exec` (GPT-5.5, xhigh) to compile ARC tasks into
minimal static-shape ONNX nets, verifies every candidate independently on
all train+test+arc-gen pairs, golfs the cost, and auto-submits to Kaggle
every N solves.

## Quickstart
1. Host prereqs (once): `pip install onnx onnxruntime numpy kaggle`,
   `codex login` (or OPENAI_API_KEY), Kaggle token in ~/.kaggle/kaggle.json.
2. Drop all 400 task JSONs into `tasks/`.
3. `python3 bootstrap_refs.py`  -> verified Python refs for ~all tasks (arc-dsl, MIT).
4. **ALIGN contract.py** with the official evaluator (download comp data +
   host starter notebook; drop the official cost fn as `official_scorer.py`).
   Do NOT skip this: local green means nothing if the I/O convention differs.
5. Dry run one task: `NG_SUBMIT=0 ATTEMPTS=1 GOLF=0 ./run.sh task001`
6. Full run, sharded across terminals:
   `./run.sh 'task0*'` / `./run.sh 'task1*'` / `./run.sh 'task2*'` / `./run.sh 'task3*'`
   (add `./run.sh task400` or widen a glob for the leftover)

Knobs (env): MODEL (default gpt-5.5-codex — set to your exact codex model
string), EFFORT (xhigh), ATTEMPTS (3), GOLF (2), TMO (2400s), SUBMIT_EVERY
(25), NG_SUBMIT=0 to build zips without submitting, NG_COMP.

State: `best/` holds only independently verified models; `state.tsv` logs
results; the loop is resumable (skips tasks already in best/). Failures put
the verifier's exact complaint into the next attempt's prompt.
