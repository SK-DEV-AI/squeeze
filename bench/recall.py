#!/usr/bin/env python3
"""Recall@k harness for squeeze embeddings (the modality yardstick).

Compares squeeze embedding modes against the HF reference implementation
(transformers AutoModel, f32 load of the bf16 safetensors checkpoint,
README last-token-pool + L2-normalise recipe) on a fixed retrieval corpus
with known relevance (BEIR FiQA subset, see --corpus provenance).

Metrics per mode: recall@1/@5/@10, MRR, mean gold rank (vs qrels), and
agreement with the HF ranking (overlap@10, Spearman over the full ranking)
plus per-text cosine stats vs HF. Modes: `default` (batched f32-KV),
`q8kv` (v1 trunk Q8_0 KV), `exact` (scalar f32-act+f32-KV; evaluated on a
restricted sub-corpus because it runs at ~1.6 tok/s).

Usage:
  ../tokvenv/bin/python bench/recall.py \
      --corpus ../embeddings-lane/corpus/fiqa-subset.json \
      --hf-model ../embeddings-lane/hf-model \
      --binary ./target/release/squeeze \
      --modes default,q8kv,exact-subset

Server modes spawn `squeeze serve` on a scratch port with the mode's env
and drive POST /v1/embeddings; HF embeddings are cached next to the corpus
(<corpus>.hf.npz) unless --no-cache.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
import urllib.request

import numpy as np


def hf_embed(texts, model_dir, batch=16):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
    model = AutoModel.from_pretrained(model_dir, dtype=torch.float32).eval()
    lens = [len(tok(t)["input_ids"]) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: -lens[i])
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    t0 = time.time()
    done_tok = 0
    # token-budget batches (longest first): eager attention on a 16x1748
    # batch OOMs an 8 GiB box shared with other lanes.
    groups = []
    cur = []
    cur_max = 0
    for i in order:
        if cur and (len(cur) + 1) * max(cur_max, lens[i]) > 8192:
            groups.append(cur)
            cur = []
            cur_max = 0
        cur.append(i)
        cur_max = max(cur_max, lens[i])
    if cur:
        groups.append(cur)
    for gi, idx in enumerate(groups):
        b = tok([texts[i] for i in idx], padding=True, truncation=True,
                max_length=8192, return_tensors="pt")
        with torch.no_grad():
            h = model(**b).last_hidden_state
        # left padding: last position is the last real token for every row
        e = F.normalize(h[:, -1], p=2, dim=1).numpy()
        for j, i in enumerate(idx):
            out[i] = e[j]
        done_tok += int(b["attention_mask"].sum())
        print(f"  [hf] batch {gi + 1}/{len(groups)} ({len(idx)} texts), "
              f"cumulative {done_tok} tok, {time.time() - t0:.1f}s", flush=True)
    print(f"  [hf] total {time.time() - t0:.1f}s")
    return out


def server_embed(texts, binary, gguf, env_extra, port, ctx, batch):
    env = dict(os.environ)
    env.pop("SQUEEZE_EMBED_F32", None)
    env.pop("SQUEEZE_EMBED_F32KV", None)
    env.pop("SQUEEZE_EMBED_Q8KV", None)
    env.pop("SQUEEZE_EMBED_TOKENLOOP", None)
    env.pop("SQUEEZE_EMBED_CUDA", None)
    env.update(env_extra)
    proc = subprocess.Popen(
        [binary, "serve", gguf, "--port", str(port), "--ctx", str(ctx)],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("squeeze server did not come up")
        with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
            models = json.load(r)["data"]
        model = next(m["id"] for m in models if "Embedding" in m["id"] or "embedding" in m["id"])
        out = []
        usage_tok = 0
        t0 = time.time()
        for s in range(0, len(texts), batch):
            chunk = texts[s:s + batch]
            body = json.dumps({"model": model, "input": chunk}).encode()
            req = urllib.request.Request(base + "/v1/embeddings", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=3600) as r:
                d = json.load(r)
            usage_tok += d["usage"]["prompt_tokens"]
            for row in sorted(d["data"], key=lambda r: r["index"]):
                out.append(row["embedding"])
            print(f"  [squeeze] {min(s + batch, len(texts))}/{len(texts)} texts, "
                  f"{usage_tok} tok, {time.time() - t0:.1f}s", flush=True)
        wall = time.time() - t0
        arr = np.array(out, dtype=np.float32)
        return arr, {"wall_s": wall, "prompt_tokens": usage_tok,
                     "tok_s": usage_tok / max(wall, 1e-9)}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def metrics(q_emb, p_emb, queries, passages):
    """queries/passages: lists of dicts {id,text,gold?}; single-gold qrels."""
    p_index = {p["id"]: i for i, p in enumerate(passages)}
    sims = q_emb @ p_emb.T
    ranks = []
    r1 = r5 = r10 = 0
    mrr = 0.0
    for qi, q in enumerate(queries):
        order = np.argsort(-sims[qi])
        gold_pos = [int(np.where(order == p_index[g])[0][0]) + 1 for g in q["gold"]]
        best = min(gold_pos)
        ranks.append(best)
        r1 += best <= 1
        r5 += best <= 5
        r10 += best <= 10
        mrr += 1.0 / best
    n = len(queries)
    return {
        "n_queries": n,
        "recall@1": r1 / n,
        "recall@5": r5 / n,
        "recall@10": r10 / n,
        "mrr": mrr / n,
        "mean_gold_rank": float(np.mean(ranks)),
        "full_rankings": np.argsort(-sims, axis=1),
    }


def agreement(sq_sims_rankings, hf_rankings):
    overlap10 = []
    spear = []
    for a, b in zip(sq_sims_rankings, hf_rankings):
        overlap10.append(len(set(a[:10]) & set(b[:10])) / 10.0)
        ra = np.empty(len(a)); ra[a] = np.arange(len(a))
        rb = np.empty(len(b)); rb[b] = np.arange(len(b))
        spear.append(float(np.corrcoef(ra, rb)[0, 1]))
    return {"overlap@10_vs_hf": float(np.mean(overlap10)),
            "spearman_vs_hf": float(np.mean(spear))}


def cosine_stats(a, b):
    c = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return {"mean": float(c.mean()), "min": float(c.min()),
            "p5": float(np.percentile(c, 5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--hf-model", required=True)
    ap.add_argument("--binary", default="./target/release/squeeze")
    ap.add_argument("--gguf", default="/home/sk/inference-research/models/Qwen3-Embedding-0.6B-Q8_0.gguf")
    ap.add_argument("--modes", default="default,q8kv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--exact-queries", type=int, default=6)
    ap.add_argument("--exact-passages", type=int, default=36)
    args = ap.parse_args()

    corpus = json.load(open(args.corpus))
    queries, passages = corpus["queries"], corpus["passages"]
    texts = [q["text"] for q in queries] + [p["text"] for p in passages]
    nq = len(queries)

    cache = args.corpus + ".hf.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        if z["emb"].shape[0] == len(texts):
            hf = z["emb"]
            print(f"[hf] loaded cache {cache}")
        else:
            hf = None
    else:
        hf = None
    if hf is None:
        print("[hf] computing reference embeddings (f32, length-grouped batches)")
        hf = hf_embed(texts, args.hf_model)
        np.savez(cache, emb=hf)
        print(f"[hf] cached to {cache}")

    hf_q, hf_p = hf[:nq], hf[nq:]
    hf_m = metrics(hf_q, hf_p, queries, passages)
    print(f"\nHF reference: recall@1={hf_m['recall@1']:.3f} recall@10={hf_m['recall@10']:.3f} "
          f"MRR={hf_m['mrr']:.3f} mean_gold_rank={hf_m['mean_gold_rank']:.1f}")

    results = {"corpus": args.corpus, "provenance": corpus.get("provenance"),
               "hf": {k: v for k, v in hf_m.items() if k != "full_rankings"},
               "modes": {}}
    mode_env = {
        "default": {},
        "q8kv": {"SQUEEZE_EMBED_Q8KV": "1"},
        "cuda": {"SQUEEZE_CUDA": "1"},
        "exact": {"SQUEEZE_EMBED_F32": "1", "SQUEEZE_EMBED_F32KV": "1"},
    }
    mode_arrays = {}
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    hf_rankings = hf_m["full_rankings"]
    for mi, mode in enumerate(modes):
        if mode.startswith("exact"):
            mode = "exact"
        exact_subset = mode == "exact"
        if exact_subset:
            # restricted corpus: first N queries + their golds + seeded distractors
            rng = random.Random(7)
            qs = queries[:args.exact_queries]
            gold_ids = [g for q in qs for g in q["gold"]]
            distract = [p["id"] for p in passages if p["id"] not in gold_ids]
            rng.shuffle(distract)
            keep = gold_ids + distract[:max(0, args.exact_passages - len(gold_ids))]
            rng.shuffle(keep)
            p_by_id = {p["id"]: p for p in passages}
            sub_passages = [p_by_id[i] for i in keep]
            sub_texts = [q["text"] for q in qs] + [p["text"] for p in sub_passages]
            idx_map = {t: i for i, t in enumerate(texts)}
            # texts may repeat in principle; subset selection by object identity above
            # uses first occurrence — FiQA subset texts are unique in practice.
            use_q, use_p = qs, sub_passages
            use_texts = sub_texts
            hf_use = hf[[idx_map[t] for t in sub_texts]]
            batch = 1
            print(f"\n[exact] restricted corpus: {len(qs)} queries, {len(sub_passages)} passages")
        else:
            use_q, use_p, use_texts = queries, passages, texts
            hf_use = hf
            batch = 24
        print(f"\n[squeeze:{mode}] embedding {len(use_texts)} texts "
              f"(env={mode_env[mode] if mode!='exact' else mode_env['exact']})")
        sq, info = server_embed(
            use_texts, args.binary, args.gguf,
            mode_env[mode if mode != "exact" else "exact"],
            port=18241 + mi * 7, ctx=args.ctx, batch=batch)
        sq_q, sq_p = sq[:len(use_q)], sq[len(use_q):]
        m = metrics(sq_q, sq_p, use_q, use_p)
        hf_m_sub = metrics(hf_use[:len(use_q)], hf_use[len(use_q):], use_q, use_p)
        entry = {k: v for k, v in m.items() if k != "full_rankings"}
        entry["hf_same_corpus"] = {k: v for k, v in hf_m_sub.items() if k != "full_rankings"}
        entry["agreement"] = agreement(m["full_rankings"], hf_m_sub["full_rankings"])
        entry["cosine_vs_hf"] = cosine_stats(sq, hf_use)
        entry["timing"] = info
        results["modes"][mode] = entry
        if not exact_subset:
            mode_arrays[mode] = sq
        print(f"squeeze[{mode}]: recall@1={entry['recall@1']:.3f} recall@10={entry['recall@10']:.3f} "
              f"MRR={entry['mrr']:.3f} gold_rank={entry['mean_gold_rank']:.1f} "
              f"overlap@10={entry['agreement']['overlap@10_vs_hf']:.3f} "
              f"spearman={entry['agreement']['spearman_vs_hf']:.4f} "
              f"cos mean={entry['cosine_vs_hf']['mean']:.6f} min={entry['cosine_vs_hf']['min']:.6f} "
              f"[{info['tok_s']:.1f} tok/s, {info['wall_s']:.1f}s]")

    if "cuda" in mode_arrays and "default" in mode_arrays:
        cross = cosine_stats(mode_arrays["cuda"], mode_arrays["default"])
        results["cuda_vs_cpu_default"] = cross
        print(f"\ncuda vs cpu-default cosine: mean={cross['mean']:.6f} "
              f"min={cross['min']:.6f} p5={cross['p5']:.6f}")

    out = args.out or (args.corpus + ".recall-results.json")
    json.dump(results, open(out, "w"), indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
