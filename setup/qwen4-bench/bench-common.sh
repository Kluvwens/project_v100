# Source from the benchmark drivers. Refuse to stop sessions created by another invocation.
release_model() {
    local owner
    if tmux has-session -t =llm 2>/dev/null; then
        owner=$(tmux show-environment -t =llm V100_RUN_ID) || return 1
        [[ $owner == "V100_RUN_ID=$V100_RUN_ID" ]] || return 1
        tmux kill-session -t =llm || return 1
        sleep 3
    fi
    env -u CARD V100_ENSURE=1 bash "$HOME/start-comfy.sh"
}

start_run() {
    local label=$1 out=$2 runner=$3
    [[ $label =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || return 1
    export BENCH_MODEL=$4 BENCH_ARGS="--request-log-jsonl $out/reqlog.jsonl"
    mkdir -p "$out"
    exec 7>"$out/.run-lock"
    flock -n 7 || return 1
    python3 - "$out" "$runner" "$label" <<'PY'
import hashlib, json, os, pathlib, re, sys, time
out, runner, label = sys.argv[1:]
out, home = pathlib.Path(out), pathlib.Path.home()
model = pathlib.Path(os.environ["BENCH_MODEL"]).resolve(strict=True)
files = [pathlib.Path(runner), home/"llm/bench/bench-common.sh", home/"llm-rp-test.py", home/"start-ninfer.sh"]
if runner.endswith("run-bench.sh"):
    files += [home/"llm-qual-eval.py", home/"llm/bench/qwen4_bench.py", home/"grade_sandbox.py", home/"grading/worker.py"]
meta = pathlib.Path(str(model) + ".conversion.json")
files.append(meta)
version = re.match(r"v1(\d)(?:\D|$)", label)
sys.path.insert(0, str(home))
from qwen_artifact import verify
verify(model, f"v1.{version[1]}" if version else None)
files.append(home/"qwen_artifact.py")
sig =sig = {"model": str(model), "bytes": model.stat().st_size, "mtime": model.stat().st_mtime_ns,
       "scripts": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
       "settings": {k: os.getenv(k) for k in "LITE AIME_EFFORTS DRAFT CTX KV VISION BIN PREFILL_CHUNK NGRAM_RAM".split()}}
manifest = out/"run.json"
if (out/"DONE").exists():
    sys.exit("Completed run. Choose a fresh label.")
if manifest.exists():
    if sig != json.loads(manifest.read_bytes()):
        sys.exit("Run inputs changed. Choose a fresh label.")
elif any(p.name != ".run-lock" for p in out.iterdir()):
    sys.exit("Unverified prior results. Choose a fresh label.")
else:
    with manifest.open("x") as f:
        json.dump(sig, f, indent=2)
# A block is reusable only if all requested responses made it to disk.
import runpy
for kind in ("low", "off"):
    result = out/f"rp-{kind}.json"
    if result.exists():
        data = json.loads(result.read_bytes())
        scenes = runpy.run_path(str(home/"llm-rp-test.py"))["SCENES"]
        seeds = range(4, 8) if runner.endswith("rp-rerun.sh") else range(1, 4)
        expected = {(k, seed) for k in scenes for seed in seeds}
        rows = data["transcripts"]
        if (data["label"] != f"{label}-rp-{kind}" or len(rows) != len(expected)
                or {(r["scene"], r["seed"]) for r in rows} != expected
                or any(len(r["turns"]) != len(scenes[r["scene"]]["turns"])
                       or any(not t["content"].strip() for t in r["turns"]) for r in rows)):
            sys.exit("Invalid RP block. Choose a fresh label.")
if (out/"hard3.json").exists():
    data = json.loads((out/"hard3.json").read_bytes())
    cases = runpy.run_path(str(home/"llm-qual-eval.py"))["HARD_CASES"]
    rows = data["results"]
    expected = {(c["id"], rep) for c in cases for rep in range(3)}
    if (data["label"] != f"{label}-hard3" or len(rows) != len(expected)
            or {(r["id"], r["rep"]) for r in rows} != expected
            or any("error" in r or "score" not in r for r in rows)):
        sys.exit("Invalid hard suite. Choose a fresh label.")
for retry in range(121):
    jobs = json.loads((home/"discord-bot/state.json").read_bytes())["jobs"]
    if not any(j.get("lane", "big") == "big" for j in jobs):
        break
    time.sleep(30)
else:
    sys.exit("Timed out waiting for queued jobs")
PY
    V100_RUN_ID=$(python3 -c 'import uuid;print(uuid.uuid4().hex)')
    export V100_RUN_ID
    trap 'release_model' EXIT
    EXTRA_ARGS="$BENCH_ARGS" bash "$HOME/start-ninfer.sh" "$BENCH_MODEL" 7>&-
}

finish_run() {
    release_model
    trap - EXIT
    touch "$1/DONE"
    exec 7>&-
}
