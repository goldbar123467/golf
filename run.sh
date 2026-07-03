#!/usr/bin/env bash
# NeuroGolf-2026 codex loop.   Usage: ./run.sh ['task0*' glob to shard]
# Needs beside it: verify.py contract.py prompt.tmpl golf.tmpl
#   make_submission.py tasks/*.json  (optional refs/taskNNN.py bootstraps)
# Host needs once: pip install onnx onnxruntime numpy kaggle; codex login
# Env: MODEL EFFORT ATTEMPTS GOLF TMO SUBMIT_EVERY NG_SUBMIT=0(dry)
set -u
R="$(cd "$(dirname "$0")" && pwd)"; cd "$R"
M="${MODEL:-gpt-5.5-codex}" E="${EFFORT:-xhigh}" A="${ATTEMPTS:-3}"
G="${GOLF:-2}" T="${TMO:-2400}" S="${SUBMIT_EVERY:-25}" GLOB="${1:-task*}"
mkdir -p best wk logs; touch state.tsv

cx(){ # $1=workdir $2=promptfile : one codex run, transcript to codex.log
  timeout "$T" codex exec --skip-git-repo-check --sandbox workspace-write \
    --cd "$1" -m "$M" -c model_reasoning_effort="$E" \
    --output-last-message "$1/last.txt" "$(cat "$2")" >>"$1/codex.log" 2>&1
}
vr(){ # pristine re-verify (never trust the model's own claim of success)
  python3 "$R/verify.py" --task "$R/tasks/$2.json" --onnx "$1/task.onnx" \
    2>>"logs/$2.log"
}
sc(){ printf '%s' "$1" | sed -n 's/.*score=\([0-9.]*\).*/\1/p'; }

for f in tasks/$GLOB.json; do
  [ -e "$f" ] || continue
  tid="$(basename "$f" .json)"; w="wk/$tid"
  [ -s "best/$tid.onnx" ] && continue           # resumable: skip solved
  echo "=== $tid $(date +%T) ==="
  rm -rf "$w"; mkdir -p "$w"
  cp "$f" "$w/task.json"; cp verify.py contract.py "$w/"
  [ -f "refs/$tid.py" ] && cp "refs/$tid.py" "$w/ref_solver.py"
  best=""; bs=0
  for i in $(seq 1 "$A"); do                    # ---- solve attempts ----
    sed -e "s/{{TID}}/$tid/g" -e "s/{{ATT}}/$i/g" prompt.tmpl >"$w/p.txt"
    [ -s "$w/fb.txt" ] && { printf '\nPREVIOUS ATTEMPT FEEDBACK:\n' \
      >>"$w/p.txt"; cat "$w/fb.txt" >>"$w/p.txt"; }
    cx "$w" "$w/p.txt"
    if out="$(vr "$w" "$tid")"; then best="$out"; bs="$(sc "$out")"; break
    fi
    printf '%s\n' "$out" | tail -c 1500 >"$w/fb.txt"
    echo "  attempt $i failed: $(tail -c 160 "$w/fb.txt")"
  done
  if [ -z "$best" ]; then
    printf '%s\tFAIL\t%s\n' "$tid" "$(date -Is)" >>state.tsv
    echo "  $tid FAILED after $A attempts"; continue
  fi
  cp "$w/task.onnx" "best/$tid.onnx"
  for i in $(seq 1 "$G"); do                    # ---- golf rounds ----
    python3 "$R/verify.py" --task "$f" --onnx "best/$tid.onnx" --explain \
      >"$w/cost.txt" 2>/dev/null
    cp "best/$tid.onnx" "$w/task.onnx"
    sed "s/{{TID}}/$tid/g" golf.tmpl >"$w/p.txt"
    printf '\nCURRENT PASSING MODEL:\n' >>"$w/p.txt"
    cat "$w/cost.txt" >>"$w/p.txt"
    cx "$w" "$w/p.txt"
    out="$(vr "$w" "$tid")" || continue
    ns="$(sc "$out")"
    if awk -v a="$ns" -v b="$bs" 'BEGIN{exit !(a>b)}'; then
      cp "$w/task.onnx" "best/$tid.onnx"; best="$out"; bs="$ns"
      echo "  golf$i improved -> $out"
    fi
  done
  printf '%s\tOK\t%s\n' "$tid" "$best" >>state.tsv
  echo "  DONE $best"
  python3 make_submission.py --every "$S" || true   # gated auto-submit
done
python3 make_submission.py --every 1 || true        # flush stragglers
echo "loop complete: $(ls best 2>/dev/null | wc -l) solved; see state.tsv"
