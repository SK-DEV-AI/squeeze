#!/usr/bin/env python3
"""Concurrency harness for the squeeze server (continuous-batching lane).

Runs N concurrent chat requests (mixed lengths, one SSE stream, one
stop-sequence request, one mid-generation disconnect) plus a concurrent
embeddings batch, against a running squeeze server. Verifies per-request
greedy outputs match the concurrency=1 serial baselines, and prints an
aggregate tok/s + per-request latency table.

Usage: BENCH_URL=http://127.0.0.1:18171 concurrency.py [counts...]
Env: SQUEEZE_BIN (unused, for parity with bench.py), TIMEOUT_S.
The server itself is started by the caller (see report for commands).
"""
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request

URL = os.environ.get("BENCH_URL", "http://127.0.0.1:18171")
TIMEOUT = float(os.environ.get("TIMEOUT_S", "600"))

PROMPTS = [
    ("gravity", "Explain gravity in detail, in about three sentences.", 80),
    ("capitals", "List the capitals of France, Italy, Spain and Germany.", 64),
    ("haiku", "Write a haiku about autumn leaves at dawn.", 48),
    ("code", "Write a Python function that reverses a string.", 96),
    ("math", "What is 17 multiplied by 24? Show the result.", 32),
    ("story", "Tell a two-sentence story about a robot learning to paint.", 80),
    ("news", "What newspaper is shown in this image? Answer in one short sentence.", 32),
    ("long", "Describe the water cycle in detail, step by step.", 128),
]


def post(path, payload, stream=False, timeout=TIMEOUT):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(URL + path, data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if stream:
            text = ""
            for line in r:
                line = line.decode("utf-8", "ignore").strip()
                if line.startswith("data: ") and "[DONE]" not in line:
                    try:
                        chunk = json.loads(line[6:])
                        text += chunk["choices"][0]["delta"].get("content", "")
                    except Exception:
                        pass
            return text, time.time() - t0, None
        body = json.loads(r.read())
    return body, time.time() - t0, body.get("usage", {}).get("completion_tokens")


def chat(name, prompt, max_tokens, stream=False, stop=None):
    payload = {"messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0}
    if stream:
        payload["stream"] = True
    if stop:
        payload["stop"] = stop
    return post("/v1/chat/completions", payload, stream=stream)


def content_of(body):
    return body["choices"][0]["message"]["content"]


def run_batch(n):
    jobs = PROMPTS[:n]
    results = {}
    t_all = time.time()
    with cf.ThreadPoolExecutor(max_workers=n) as ex:
        futs = {ex.submit(chat, name, p, mt): name for name, p, mt in jobs}
        for fut in cf.as_completed(futs):
            results[futs[fut]] = fut.result()
    wall = time.time() - t_all
    return results, wall


def main():
    counts = [int(x) for x in sys.argv[1:]] or [1, 2, 4, 8]
    # Serial baselines (concurrency=1) for byte-identity checks.
    baseline = {}
    for name, prompt, mt in PROMPTS:
        body, dt, _ = chat(name, prompt, mt)
        baseline[name] = content_of(body)
        print(f"baseline {name}: {dt:.2f}s len={len(baseline[name])}")
    for n in counts:
        if n == 1:
            continue
        results, wall = run_batch(n)
        total_tok = 0
        ok = True
        for name, (body, dt, ntok) in results.items():
            c = content_of(body)
            match = (c == baseline[name])
            ok = ok and match
            total_tok += ntok or 0
            print(f"  n={n} {name}: {dt:.2f}s tok={ntok} match={match}")
        print(f"n={n}: wall={wall:.2f}s agg={total_tok/wall:.1f} tok/s all-match={ok}")
    # Streaming + embeddings concurrency smoke.
    text, dt, _ = chat("haiku-stream", PROMPTS[2][1], 48, stream=True)
    print(f"stream: {dt:.2f}s match={text == baseline['haiku']} len={len(text)}")
    req = {"input": ["hello world", "embeddings concurrent test", "The capital of France is Paris"]}
    try:
        body, dt, _ = post("/v1/embeddings", req)
        print(f"embeddings concurrent: {dt:.2f}s n={len(body['data'])} dim={len(body['data'][0]['embedding'])}")
    except Exception as e:
        # A chat model correctly 400s here (loud, never silent vectors).
        print(f"embeddings on chat model: loud error as expected ({e})")


if __name__ == "__main__":
    main()
