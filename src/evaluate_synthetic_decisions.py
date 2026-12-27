"""Compare a synthetic-only nearest-centre baseline with synthetic 3-shot Decisions on Porto."""
import argparse
import hashlib
import json
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cluster import Groups
from decide import QUESTION, Recording, ask, describe, examples_block, request_body, select_examples
from evaluate_stitched import load
from synth import SHARED, generate

CACHE = Path(__file__).parents[1] / "data/porto_synthetic_decisions_3shot.jsonl"
COUNT = 300
PORTO_CLIPS = 832
QUESTION_SIX = {**QUESTION, "choices": [c for c in QUESTION["choices"] if c["value"] in SHARED]}


def synthetic_flights():
    rng = np.random.default_rng(0)
    return [generate(maneuver, rng) for maneuver in SHARED for _ in range(COUNT)]


def examples(flights, labels):
    candidates = [Recording(f"{maneuver}-{i % COUNT + 1:03d}", maneuver, "synthetic", "", len(flight), describe(flight))
                  for i, (flight, maneuver) in enumerate(zip(flights, labels, strict=True))]
    return select_examples(candidates, 3, maneuvers=(c["value"] for c in QUESTION_SIX["choices"]))


def porto_clips():
    return [(f.iloc[a:b].reset_index(drop=True), maneuver)
            for f, maneuver, (a, b), _ in load()[0] if maneuver in SHARED]


def requests(clips, selected):
    block = examples_block(selected)
    return [request_body(describe(f), block, question=QUESTION_SIX) for f, _ in clips]


def cached():
    if not CACHE.exists():
        return {}
    with CACHE.open() as f:
        return {r["request_hash"]: r for r in map(json.loads, f)}


def estimated_cost(bodies):
    tokens = [(len(b) + 3) // 4 for b in bodies]
    return sum(tokens), sum(t * (0.20 if t > 272_000 else 0.10) for t in tokens) / 1_000_000


def measured_cost(usage):
    tokens = usage["input_tokens"]
    detail = usage.get("input_tokens_details") or {}
    cost = tokens * .10 - detail.get("cached_tokens", 0) * .09 + detail.get("cache_write_tokens", 0) * .025
    return cost * (2 if tokens > 272_000 else 1) / 1_000_000


def predict(probabilities):
    names = sorted(SHARED)
    scores = [probabilities.get(n, 0) for n in names]
    return names[np.argmax(scores)] if any(scores) else None


def infer(job):
    key, body = job
    try:
        reply = ask(body)
    except RuntimeError as error:
        status = str(error).partition(":")[0]
        raise RuntimeError(f"Decisions request failed (HTTP {status})" if status.isdecimal()
                           else "Decisions request failed after retries") from None
    answer = reply["answers"][0]
    return {"request_hash": key, "probabilities": {p["value"]: p["probability"] for p in answer.get("probabilities", [])},
            "usage": reply["usage"]}


def report(truth, baseline, decisions=None):
    results = [baseline == truth]
    if decisions is not None:
        results.append(decisions == truth)
    print("| Porto maneuver | Clips | Nearest centre |" + (" Synthetic 3-shot |" if decisions is not None else ""))
    print("| --- | ---: | ---: |" + (" ---: |" if decisions is not None else ""))
    for name, mask in [("All", np.ones(len(truth), bool)), *((n, truth == n) for n in sorted(SHARED))]:
        values = " | ".join(f"{hits[mask].mean():.2%}" for hits in results)
        print(f"| {name} | {mask.sum()} | {values} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="fill the answer cache, then score")
    mode.add_argument("--score", action="store_true", help="score a complete answer cache offline")
    mode.add_argument("--dry-run", action="store_true", help="print the baseline and estimated cost offline (default)")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="Gimbal lock")
    clips = porto_clips()
    if len(clips) != PORTO_CLIPS:
        parser.error(f"expected {PORTO_CLIPS} Porto benchmark clips, found {len(clips)}; "
                     "download the full dataset with src/fetch_porto.py")
    truth = np.array([label for _, label in clips])
    if not set(SHARED).issubset(truth):
        parser.error("missing Porto clips; download the full dataset with src/fetch_porto.py")
    flights, labels = synthetic_flights(), np.repeat(SHARED, COUNT)
    baseline = Groups().fit(flights, labels)([f for f, _ in clips])[2]
    selected = examples(flights, labels)
    bodies = requests(clips, selected)
    keys = [hashlib.sha256(b).hexdigest() for b in bodies]
    rows = cached()
    todo = {key: body for key, body in zip(keys, bodies, strict=True) if key not in rows}
    tokens, usd = estimated_cost(todo.values())
    print(f"{len(clips)} test clips; {len(todo)} uncached requests, ~{tokens:,} input tokens, ~${usd:.4f} standard uncached")
    print("Example IDs: " + ", ".join(r.file for r in selected))
    if not (args.run or args.score):
        report(truth, baseline)
        return
    if args.run and todo:
        if usd > 5:
            parser.error("estimated cost exceeds $5; no API requests made")
        if not os.environ.get("OPENAI_API_KEY"):
            parser.error("set OPENAI_API_KEY to fill the cache")
        with CACHE.open("a") as out, ThreadPoolExecutor(2) as pool:
            for i, row in enumerate(pool.map(infer, todo.items(), buffersize=3), 1):
                out.write(json.dumps(row) + "\n")
                out.flush()
                rows[row["request_hash"]] = row
                if i % 100 == 0:
                    print(f"{i}/{len(todo)}", flush=True)
    if any(key not in rows for key in keys):
        parser.error("cache is incomplete; use --dry-run to estimate cost or --run to fill it")
    predictions = np.array([predict(rows[key]["probabilities"]) for key in keys], object)
    report(truth, baseline, predictions)
    usage = [rows[key]["usage"] for key in dict.fromkeys(keys)]
    print(f"{len(usage)} cached responses; {sum(p is None for p in predictions)} refusals; "
          f"{sum(u['input_tokens'] for u in usage):,} input / {sum(u.get('output_tokens', 0) for u in usage):,} output tokens; "
          f"${sum(map(measured_cost, usage)):.4f} at standard Decisions API rates")


if __name__ == "__main__":
    main()
