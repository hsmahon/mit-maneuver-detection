"""Synthetic maneuvers with known geometry: python src/test_flight.py"""
import hashlib
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from decide import DEFINITIONS, QUESTION, Recording, describe, dry_run, held_out_folds, requests_for, select_examples
from evaluate_decisions import compare_shots
from evaluate_synthetic_decisions import QUESTION_SIX, examples as synthetic_examples, main as synthetic_main, predict, requests as synthetic_requests
from flight import COLUMNS, facts
from rules import label
from synth import SHARED


def fly(*steps, speed=110.0):
    """steps: (seconds, roll deg, pull deg, yaw deg) flown about the aircraft's own axes."""
    r, frames = Rotation.identity(), []
    for seconds, *turn in steps:
        n = int(seconds * 5)
        for _ in range(n):
            r = r * Rotation.from_rotvec(np.radians(np.array(turn) / n))
            frames.append(r)
    heading, pitch, roll = np.array([x.as_euler("ZYX", degrees=True) for x in frames]).T
    north, east, down = np.array([x.apply([speed, 0, 0]) for x in frames]).T
    t = np.arange(len(frames)) / 5 + 1
    return pd.DataFrame(dict(zip(COLUMNS, [
        t, np.cumsum(east) / 5, np.cumsum(north) / 5, np.cumsum(-down) / 5 + 1000,
        east, north, -down, heading % 360, pitch, roll])))


CASES = {
    "Immelmann": [(10, 0, 180, 0), (3, 180, 0, 0)],
    "Split-S": [(3, 180, 0, 0), (10, 0, 180, 0)],
    "HalfCubanEight": [(12, 0, 225, 0), (3, 180, 0, 0), (3, 0, 45, 0)],
    "CubanEight": [(12, 0, 225, 0), (3, 180, 0, 0), (14, 0, 270, 0), (3, 180, 0, 0), (3, 0, 45, 0)],
    "Roll": [(1, 0, 15, 0), (4, 360, 0, 0)],
}

for name, steps in CASES.items():
    got = label(facts(fly(*steps)))
    assert got == name, (name, got, facts(fly(*steps)))
x = facts(fly(*CASES["Immelmann"]))
assert abs(x["roll_net"] - 180) < 8 and abs(x["pull_total"] - 180) < 8 and x["altitude_change"] > 0

recordings = []
for pilot in range(5):
    f = fly((2 + pilot, 90, 0, 0))
    for name in DEFINITIONS:
        recordings.append(Recording(f"{name}_{pilot}.csv", name, str(pilot), "Good" if pilot < 2 else "Bad", len(f), describe(f)))
requests = {shots: {r.file: json.loads(body) for r, body in requests_for(recordings, shots)} for shots in (0, 1, 3)}
assert all(set(variant) == {r.file for r in recordings} for variant in requests.values())
for training, test in held_out_folds(recordings):
    train = [recordings[i] for i in training]
    pilots = {recordings[i].pilot for i in test}
    examples = {shots: select_examples(train, shots) for shots in (1, 3)}
    for name in DEFINITIONS:
        chosen = [r for r in examples[3] if r.maneuver == name]
        assert len(chosen) == 3 and all(r.pilot not in pilots for r in chosen)
        assert chosen[0] in examples[1] and chosen[0].grade == "Good"
        assert chosen[0].pilot == str(min(int(r.pilot) for r in train if r.grade == "Good"))
        assert [r.grade for r in chosen].count("Good") == sum(r.grade == "Good" and r.maneuver == name for r in train)
    assert select_examples(train[::-1], 3) == examples[3]
    for i in test:
        r = recordings[i]
        baseline = {"model": "gpt-6-luna", "input": r.text, "questions": [QUESTION]}
        assert requests[0][r.file] == baseline
        for shots, selected in examples.items():
            block = "\n\n".join("True maneuver: " + e.maneuver + "\n" + e.text for e in selected)
            assert requests[shots][r.file] == {**baseline, "input": f"Labeled examples:\n\n{block}\n\nRecording to classify:\n{r.text}"}

with patch("decide.ask", side_effect=AssertionError("dry-run attempted an API request")), redirect_stdout(io.StringIO()) as out:
    dry_run(recordings, (0, 1, 3))
summary = out.getvalue()
assert "65 held-out recordings" in summary and "Fold 5:" in summary
for shots in requests:
    assert f"{shots}-shot: ~" in summary

caches = {shots: {r.file: {"probabilities": {r.maneuver: 1}, "request_hash": hashlib.sha256(body).hexdigest()}
                  for r, body in requests_for(recordings, shots)} for shots in requests}
caches[1]["Approach_0.csv"]["probabilities"] = {}
caches[3]["Approach_0.csv"]["probabilities"] = dict.fromkeys(DEFINITIONS, 0)
with patch("evaluate_decisions.porto_recordings", return_value=recordings), \
     patch("evaluate_decisions.read_cache", side_effect=caches.__getitem__), redirect_stdout(io.StringIO()) as out:
    compare_shots((0, 1, 3))
assert "| All | 65 | 100.0% | 98.5% | 98.5% |" in out.getvalue()
assert "| Approach | 5 | 100.0% | 80.0% | 80.0% |" in out.getvalue()
assert "| Roll | 5 | 100.0% | 100.0% | 100.0% |" in out.getvalue()

synthetic = [fly((seconds, 90, 0, 0)) for seconds in (2, 3, 4, 5)]
selected = synthetic_examples(synthetic * len(SHARED), np.repeat(SHARED, len(synthetic)))
body, = synthetic_requests([(synthetic[0], "Immelmann")], selected)
prompt = json.loads(body)
assert prompt["model"] == "gpt-6-luna"
assert prompt["questions"] == [QUESTION_SIX]
assert QUESTION_SIX == {**QUESTION, "choices": [c for c in QUESTION["choices"] if c["value"] in SHARED]}
assert prompt["input"].endswith("Recording to classify:\n" + describe(synthetic[0]))
for name in SHARED:
    chosen = [r for r in selected if r.maneuver == name]
    assert [r.text for r in chosen] == [describe(synthetic[i]) for i in (1, 2, 0)]
    assert all(f"True maneuver: {name}\n{r.text}" in prompt["input"] for r in chosen)
assert predict({"Roll": .1, "CanopyRoll": .9}) == "CanopyRoll"
assert predict({}) is None and predict({"CanopyRoll": 0}) is None

with patch("sys.argv", ["evaluate_synthetic_decisions.py", "--run"]), \
     patch("evaluate_synthetic_decisions.porto_clips", return_value=[(synthetic[0], n) for n in SHARED]), \
     patch("evaluate_synthetic_decisions.synthetic_flights", side_effect=AssertionError("partial benchmark reached training")), \
     redirect_stderr(io.StringIO()) as err:
    try:
        synthetic_main()
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError("partial benchmark was accepted")
assert "expected 832 Porto benchmark clips, found 6" in err.getvalue()
print("ok")
