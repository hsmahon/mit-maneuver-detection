# Synthetic examples on real Porto maneuvers

On the same 832 real Porto clips, Decisions with three synthetic examples
per maneuver got **89.78%** right versus **82.33%** for the reconstructed
synthetic-only nearest-centre baseline (+7.45 percentage points). Barrel Roll
improved from **22.89%** to **85.54%**; Aileron Roll fell from **92.78%** to
**80.41%**.

| Porto maneuver | Clips | Nearest centre | Synthetic 3-shot |
| --- | ---: | ---: | ---: |
| All | 832 | 82.33% | 89.78% |
| CanopyRoll (Barrel Roll) | 83 | 22.89% | 85.54% |
| CubanEight | 56 | 91.07% | 98.21% |
| HalfCubanEight | 177 | 76.27% | 94.35% |
| Immelmann | 205 | 87.80% | 86.34% |
| Roll (Aileron Roll) | 97 | 92.78% | 80.41% |
| Split-S | 214 | 98.13% | 92.99% |

## Method

- The reconstructed baseline fits `cluster.Groups` on 300 flights per class
  from `synth.generate`, using seed 0 and `synth.SHARED` order. It uses the
  closest internal label without distance rejection or MIT catalog remapping.
  This approximates the README's 82% overall but does not reproduce its 34%
  Barrel Roll result; the table uses the reconstructed 22.89% baseline.
- Both methods score the same 832 active-trimmed clips from
  `evaluate_stitched.load()` across the six `synth.SHARED` Porto labels. No
  real clips enter centre fitting or example selection.
- Decisions uses `gpt-6-luna` and the existing question and definitions,
  restricted to those six choices. For each class, the three synthetic flights
  closest to its median duration are selected, with ties broken by generation
  index. Their `describe()` output is used verbatim with the generator's labels.
  Prediction is the highest-probability choice; refusals count as incorrect.
- This compares two methods on six pre-trimmed classes. It does not isolate
  the contribution of examples against a six-choice zero-shot control or test
  detection, unseen maneuver types, or the full 13-choice prompt.

| Example label | One-based generation indices within class |
| --- | --- |
| Immelmann | 022, 041, 064 |
| Split-S | 018, 025, 048 |
| HalfCubanEight | 026, 043, 102 |
| CubanEight | 021, 056, 112 |
| Roll | 030, 082, 109 |
| CanopyRoll | 002, 014, 021 |

## API cost and reproduction

The offline dry run estimated 2,337,032 input tokens and **$0.2337** at
standard uncached rates. The run returned 832 answers, no refusals,
2,781,037 input tokens (including 2,512,301 cache-write tokens and no cache
hits), and zero output tokens. API-reported usage cost **$0.3409** at
standard [Decisions API rates](https://developers.openai.com/api/docs/guides/decisions#pricing-and-availability).

```sh
uv run --frozen python src/evaluate_synthetic_decisions.py --dry-run
uv run --frozen python src/evaluate_synthetic_decisions.py --run  # OPENAI_API_KEY
uv run --frozen python src/evaluate_synthetic_decisions.py --score  # offline, with cache
```
