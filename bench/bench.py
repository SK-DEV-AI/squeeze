#!/usr/bin/env python3
"""squeeze vs llama.cpp CPU bench harness (same GGUF, same thread count).

Usage: bench.py <model.gguf> [threads]
Env overrides: SQUEEZE_BIN, LLAMA_BENCH.
Defaults relative to this file: ../target/release/squeeze and
../../vendor-ref/llama.cpp/build/bin/llama-bench.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
SQUEEZE = os.environ.get("SQUEEZE_BIN", os.path.join(ENGINE, "target/release/squeeze"))
LLAMA_BENCH = os.environ.get(
    "LLAMA_BENCH", os.path.join(ENGINE, "..", "vendor-ref/llama.cpp/build/bin/llama-bench"))
SHORT_PROMPT = "The capital of France is"
LONG_SENTENCE = "The history of the Roman empire spans many centuries of change. "


def run(cmd, env_extra=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
    return p.stdout, p.stderr


def parse(pattern, text, cast=float):
    m = re.search(pattern, text)
    return cast(m.group(1)) if m else float("nan")


def squeeze_long_prefill(model, threads):
    prompt = LONG_SENTENCE * 45  # ~540 tokens for qwen2-class tokenizers
    _, err = run([SQUEEZE, "run", model, "1", prompt], {"SQUEEZE_THREADS": str(threads)})
    return parse(r"prefill: .*?\(([\d.]+) tok/s\)", err), parse(r"prompt_tokens=(\d+)", err, int)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    model = sys.argv[1]
    threads = sys.argv[2] if len(sys.argv) > 2 else "4"

    out, err = run([SQUEEZE, "run", model, "32", SHORT_PROMPT],
                   {"SQUEEZE_THREADS": threads})
    sq_tg = parse(r"decode: .*?\(([\d.]+) tok/s", err)
    sq_rss = parse(r"VmHWM:\s+(\d+) kB", err)
    sq_pp, sq_pp_tokens = squeeze_long_prefill(model, threads)

    bout, _ = run([LLAMA_BENCH, "-m", model, "-t", threads, "-p", "512",
                   "-n", "128", "-r", "3", "-o", "md"])
    def llama_val(test):
        for line in bout.splitlines():
            cells = [c.strip() for c in line.split("|")]
            if len(cells) > 7 and cells[6] == test:
                return float(cells[7].split("±")[0].strip())
        return float("nan")
    lm_pp, lm_tg = llama_val("pp512"), llama_val("tg128")

    print(f"| engine | threads | prefill tok/s | decode tok/s | peak RSS |")
    print(f"|---|---|---:|---:|---:|")
    print(f"| squeeze | {threads} | {sq_pp:.1f} ({sq_pp_tokens} tok) | {sq_tg:.1f} | {sq_rss/1024:.0f} MiB |")
    print(f"| llama.cpp | {threads} | {lm_pp:.1f} (pp512) | {lm_tg:.1f} | - |")
    if lm_tg == lm_tg and sq_tg == sq_tg:
        print(f"\nratio squeeze/llama.cpp: prefill {sq_pp/lm_pp:.2f}x  decode {sq_tg/lm_tg:.2f}x")


if __name__ == "__main__":
    main()
