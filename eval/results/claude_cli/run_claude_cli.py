"""Run prompt records (gzipped JSONL with id/prompt/truth, as built by
graph-benchmark/llm/build_prompts.py) through `claude -p` on a Claude account.
One fresh single-turn call per prompt: no tools, empty system prompt, clean
environment, empty working directory (same isolation as graph-benchmark/llm/run_cli.py).
Writes one JSON per prompt with the raw answer, token usage and settings. Resumable.
Stops at the first error (e.g. a usage limit).

  python run_claude_cli.py <prompts.jsonl.gz> <model> <effort> [workers]
"""
import gzip, json, os, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
SRC, MODEL, EFFORT = sys.argv[1:4]; WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 2
CLAUDE = os.environ.get("CLAUDE_BIN", "claude")
VERSION = subprocess.run([CLAUDE, "--version"], capture_output=True, text=True).stdout.strip()
THINK_OFF = bool(os.environ.get("THINK_OFF"))   # sets MAX_THINKING_TOKENS=0 (models that allow it)
DEFAULT_SYS = bool(os.environ.get("DEFAULT_SYS"))  # Claude Code default system prompt, effort and thinking (as in the co-author's claude -p runs)
OUT = (f"runs/{MODEL}_defaultsys" if DEFAULT_SYS else f"runs/{MODEL}_effort-{EFFORT}" + ("_thinkoff" if THINK_OFF else "")); os.makedirs(OUT, exist_ok=True)
stop = threading.Event()
CAP = float(os.environ.get("WEEKLY_CAP", "1.01"))   # stop once 7-day utilisation reaches this fraction
FIVE_CAP = float(os.environ.get("FIVE_HOUR_CAP", "1.01"))   # stop once 5-hour utilisation reaches this fraction
DEADLINE = float(os.environ.get("DEADLINE_EPOCH", "inf"))   # start no new prompt after this time
util = {}
def note_usage(e):
    w = (e.get("rate_limit_info") or {}).get("unifiedWindows") or {}
    for k in ("five_hour", "seven_day"):
        if k in w and w[k].get("utilization") is not None: util[k] = w[k]["utilization"]
    if util:
        open("usage_latest.txt", "w").write(json.dumps(util)); open("usage_latest_raw.json", "w").write(json.dumps(e.get("rate_limit_info")))
        if util.get("seven_day", 0) >= CAP and not stop.is_set():
            stop.set(); print(f"WEEKLY_CAP reached: {util}", flush=True)
        if util.get("five_hour", 0) >= FIVE_CAP and not stop.is_set():
            stop.set(); print(f"FIVE_HOUR_CAP reached: {util}", flush=True)
def one(r):
    out = f"{OUT}/{r['id']}.json"
    if time.time() > DEADLINE and not stop.is_set(): stop.set(); print("DEADLINE reached", flush=True)
    if stop.is_set() or (os.path.exists(out) and os.path.getsize(out) > 0): return
    env = {k: os.environ[k] for k in ("HOME", "PATH", "USER") if k in os.environ}
    if THINK_OFF: env["MAX_THINKING_TOKENS"] = "0"
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([CLAUDE, "-p", "--model", MODEL] + ([] if DEFAULT_SYS else ["--effort", EFFORT, "--system-prompt", ""]) + ["--tools", "",
                            "--strict-mcp-config", "--no-session-persistence",
                            "--setting-sources", "", "--output-format", "stream-json", "--verbose"],
                           input=r["prompt"], capture_output=True, text=True, cwd=d, env=env, timeout=3600)
    d = None
    for line in p.stdout.splitlines():          # stream-json: one event per line
        try: e = json.loads(line)
        except Exception: continue
        if e.get("type") == "rate_limit_event": note_usage(e)
        if e.get("type") == "result": d = e
    if d is None: d = {"is_error": True, "result": (p.stderr or p.stdout)[:500]}
    if d.get("is_error") or p.returncode != 0:
        stop.set(); print(f"STOPPED at {r['id']}: {str(d.get('result'))[:300]}", flush=True); return
    json.dump({"id": r["id"], "model_requested": MODEL, "models_used": list(d.get("modelUsage", {})),
               "effort": "default" if DEFAULT_SYS else EFFORT, "thinking_off_env": THINK_OFF, "cli_version": VERSION, "system_prompt": "claude-code-default" if DEFAULT_SYS else "", "tools": "none",
               "num_turns": d.get("num_turns"), "stop_reason": d.get("stop_reason"),
               "usage": d.get("usage"), "text": d.get("result")}, open(out, "w"))
    u = d.get("usage") or {}
    print("ok", r["id"], u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0), u.get("output_tokens"), "usage", util, flush=True)
recs = sorted((json.loads(l) for l in gzip.open(SRC, "rt")), key=lambda r: len(r["prompt"]))  # smallest first
print(len(recs), "prompts ->", OUT, VERSION, flush=True)
with ThreadPoolExecutor(WORKERS) as ex: list(ex.map(one, recs))
left = sum(1 for r in recs if not (os.path.exists(f"{OUT}/{r['id']}.json") and os.path.getsize(f"{OUT}/{r['id']}.json") > 0))
print("DONE" if left == 0 else "CAPPED" if util.get("seven_day", 0) >= CAP else "CAPPED5" if util.get("five_hour", 0) >= FIVE_CAP else "INCOMPLETE", flush=True)
