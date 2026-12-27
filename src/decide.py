"""Ask OpenAI's Decisions API to name each Porto maneuver from a written description of the motion.

Needs OPENAI_API_KEY in the environment. Answers are cached in data/, so reruns only fill gaps.
"""
import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from flight import HZ, body_rotation, facts, is_moving, load_porto, porto_files

CACHE = Path(__file__).parents[1] / "data/porto_decisions.jsonl"
MODEL = "gpt-6-luna"
SHOTS = (0, 1, 3)
DEFINITIONS = {
    "TaxiRun&TakeOff": "Starts stationary or slow on the ground, accelerates along a runway and lifts off.",
    "Landing": "Descends to the ground, touches down and slows to a low speed.",
    "Approach": "A steady descent, wings mostly level, that ends while still flying.",
    "Climb": "A steady climb with wings mostly level and no aerobatic rotation.",
    "SteepCurve": "A steep banked turn: the aircraft banks without going inverted and its heading changes at roughly constant altitude.",
    "Immelmann": "A half loop upward to inverted, then a half roll to upright. Ends higher, on the opposite heading.",
    "Split-S": "A half roll to inverted, then a half loop downward to level. Ends lower, on the opposite heading.",
    "HalfCubanEight": "About five eighths of a loop, over the top and inverted heading down, then a half roll to upright and a pull out to level. Ends near the starting altitude, on the opposite heading.",
    "CubanEight": "Two half Cuban eights in a row: two separate pulls over the top, each followed by a half roll on the way down.",
    "Roll": "A full 360 degree roll about the aircraft's own long axis with little pulling and almost no change of flight path.",
    "CanopyRoll": "A barrel roll: a full 360 degree roll combined with continuous pulling, so the flight path corkscrews.",
    "Hammerhead": "Pulls to a vertical climb, slows almost to a stop, yaws about 180 degrees to point straight down, then pulls out to level.",
    "Tailslide": "Pulls to a vertical climb, slows to a stop and slides backward, then the nose drops through and it recovers from a dive.",
}
QUESTION = {
    "type": "choice", "name": "maneuver",
    "instructions": "Which maneuver was the pilot attempting? The pilot may be a novice, so it can be flown imperfectly. "
                    "Judge by the order of the pulls and rolls and by how the flight path and heading changed.",
    "choices": [{"value": k, "description": v} for k, v in DEFINITIONS.items()],
}


def attitude(pitch, roll):
    nose = next(w for limit, w in [(-60, "nose near straight down"), (-15, "nose low"), (15, "nose level"),
                                   (60, "nose high"), (91, "nose near straight up")] if pitch <= limit)
    bank = abs(roll)
    if abs(pitch) > 60:
        return nose
    wings = "wings level" if bank < 20 else "banked" if bank < 100 else "past knife-edge" if bank < 135 else "inverted"
    return f"{nose}, {wings}"


def describe(f):
    smooth = np.ones(HZ) / HZ
    rates = np.array([np.convolve(x, smooth, "same") for x in body_rotation(f).T]) * HZ
    p, q, r = rates
    kind = np.select([np.abs(p) > 25, q > 6, q < -6, np.abs(r) > 8], ["roll", "pull", "push", "yaw"], "steady")
    cuts = [0, *(np.flatnonzero(kind[1:] != kind[:-1]) + 1), len(kind)]
    steps = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a < 3 and steps:
            steps[-1][2] = b
        elif steps and steps[-1][0] == kind[a]:
            steps[-1][2] = b
        else:
            steps.append([kind[a], a, b])
    x, speed = facts(f), np.sqrt(f.vx**2 + f.vy**2 + f.vz**2)
    lines = [f"Start: {attitude(f.pitch.iloc[0], f.roll.iloc[0])}, {speed.iloc[0]:.0f} m/s."]
    for name, a, b in steps:
        turned = np.abs(rates[:, a:b].sum(axis=1)) / HZ
        what = {"roll": f"rolled {turned[0]:.0f} degrees while pulling {turned[1]:.0f}",
                "pull": f"pulled the nose {turned[1]:.0f} degrees", "push": f"pushed the nose {turned[1]:.0f} degrees",
                "yaw": f"yawed {turned[2]:.0f} degrees", "steady": "held a steady attitude"}[name]
        climb = f.zUp.iloc[b] - f.zUp.iloc[a]
        height = "about the same height" if abs(climb) < 15 else f"{abs(climb):.0f} m {'higher' if climb > 0 else 'lower'}"
        lines.append(f"{a / HZ:.0f}-{b / HZ:.0f} s: {what}; now {attitude(f.pitch.iloc[b], f.roll.iloc[b])}, "
                     f"{height}, {speed.iloc[b]:.0f} m/s.")
    lines.append(f"Overall: {x['duration']:.0f} s, rolled {x['roll_total']:.0f} degrees in total, pulled {x['pull_total']:.0f}, "
                 f"heading ended {x['heading_change']:.0f} degrees from the start, altitude changed {x['altitude_change']:+.0f} m, "
                 f"lowest speed {x['speed_min']:.0f} m/s.")
    return "\n".join(lines)


@dataclass(frozen=True)
class Recording:
    file: str
    maneuver: str
    pilot: str
    grade: str
    frames: int
    text: str


def porto_recordings():
    return [Recording(p.name, m, pilot, grade, len(f), describe(f))
            for p, m, pilot, grade in porto_files() if is_moving(f := load_porto(p))]


def select_examples(training, shots, *, maneuvers=DEFINITIONS):
    if not shots:
        return []
    examples = []
    for maneuver in maneuvers:
        candidates = [r for r in training if r.maneuver == maneuver]
        if len(candidates) < shots:
            raise ValueError(f"{maneuver}: need {shots} training examples, found {len(candidates)}")
        median = np.median([r.frames for r in candidates if r.grade == "Good"] or [r.frames for r in candidates])
        examples.extend(sorted(candidates, key=lambda r: (r.grade != "Good", abs(r.frames - median), r.file))[:shots])
    return examples


def held_out_folds(recordings):
    return GroupKFold(5).split(recordings, groups=[r.pilot for r in recordings])


def examples_block(examples):
    if not examples:
        return ""
    labeled = "\n\n".join(f"True maneuver: {r.maneuver}\n{r.text}" for r in examples)
    return f"Labeled examples:\n\n{labeled}\n\nRecording to classify:\n"


def request_body(text, examples="", *, question=QUESTION):
    return json.dumps({"model": MODEL, "input": examples + text, "questions": [question]}).encode()


def requests_for(recordings, shots):
    if not shots:
        for r in recordings:
            yield r, request_body(r.text)
        return
    for training, test in held_out_folds(recordings):
        block = examples_block(select_examples([recordings[i] for i in training], shots))
        for i in test:
            r = recordings[i]
            yield r, request_body(r.text, block)


def cache_path(shots):
    return CACHE.with_name(f"{CACHE.stem}_{shots}shot{CACHE.suffix}") if shots else CACHE


def read_cache(shots):
    path = cache_path(shots)
    if not path.exists():
        return {}
    with path.open() as source:
        return {r["file"]: r for r in map(json.loads, source)}


def cached_answer(cache, recording, body, shots):
    row = cache.get(recording.file)
    if row is not None:
        if "request_hash" in row:
            return row if row["request_hash"] == hashlib.sha256(body).hexdigest() else None
        if not shots and row["text"] == recording.text:
            return row


def ask(body):
    request = urllib.request.Request("https://api.openai.com/v1/decisions", body, {
        "Content-Type": "application/json", "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise RuntimeError(f"{e.code}: {e.read().decode()[:300]}") from None
        except OSError:
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError("the Decisions API kept failing")


def decide(job):
    recording, body = job
    reply = ask(body)
    answer = reply["answers"][0]
    probabilities = {p["value"]: p["probability"] for p in answer.get("probabilities", [])}
    return {"file": recording.file, "text": recording.text, "probabilities": probabilities,
            "tokens": reply["usage"]["input_tokens"], "request_hash": hashlib.sha256(body).hexdigest()}


def dry_run(recordings, shot_counts):
    print(f"{len(recordings)} held-out recordings across five folds ({MODEL})")
    print("Estimated input from request JSON bytes / 4; typed answers: 0 estimated output tokens (not billed).")
    print("USD at standard uncached Decisions API rates, no regional surcharge.")
    for shots in shot_counts:
        input_tokens, cost = 0, 0.0
        for _, body in requests_for(recordings, shots):
            tokens = (len(body) + 3) // 4
            input_tokens += tokens
            cost += tokens * (0.20 if tokens > 272_000 else 0.10) / 1_000_000
        print(f"{shots}-shot: ~{input_tokens:,} input tokens, 0 output tokens, ~${cost:.4f}")
    if max(shot_counts):
        for fold, (training, test) in enumerate(held_out_folds(recordings), 1):
            examples = select_examples([recordings[i] for i in training], max(shot_counts))
            print(f"Fold {fold}: {len(test)} recordings, held-out pilots "
                  + ", ".join(sorted({recordings[i].pilot for i in test})))
            for maneuver in DEFINITIONS:
                print(f"  {maneuver}: " + ", ".join(r.file for r in examples if r.maneuver == maneuver))


def run_decisions(recordings, shots):
    cache = read_cache(shots)
    todo, rows = [], []
    for recording, body in requests_for(recordings, shots):
        row = cached_answer(cache, recording, body, shots)
        if row is None:
            todo.append((recording, body))
        else:
            rows.append(row)
    with cache_path(shots).open("a") as out, ThreadPoolExecutor(8) as pool:
        for i, row in enumerate(pool.map(decide, todo), 1):
            out.write(json.dumps(row) + "\n")
            rows.append(row)
            if i % 200 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    print(len(rows), "answers,", sum(not r["probabilities"] for r in rows), "refused,", sum(r["tokens"] for r in rows), "tokens")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, choices=SHOTS, help="examples per maneuver (default: 0, or all variants in dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="report example IDs and estimate usage without calling OpenAI")
    args = parser.parse_args()
    if not args.dry_run and not os.environ.get("OPENAI_API_KEY"):
        parser.error("set OPENAI_API_KEY or use --dry-run")
    recordings = porto_recordings()
    if not recordings:
        parser.error("no moving Porto recordings; populate data/porto with src/fetch_porto.py")
    try:
        if args.dry_run:
            dry_run(recordings, SHOTS if args.shots is None else (args.shots,))
        else:
            run_decisions(recordings, args.shots or 0)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
