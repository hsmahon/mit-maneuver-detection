<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/mit-logo-white.svg">
    <img src="assets/mit-logo.svg" alt="MIT" height="90">
  </picture>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/mit-ai-accelerator.png" alt="MIT AI Accelerator" height="150">
</p>

<p align="center">
  <img src="assets/clusters.png" alt="Map of the maneuver groups: each dot is one maneuver, colored by its group" width="100%">
</p>

> [!WARNING]
> We are still awaiting the MIT Maneuver ID data. Everything here was built on other public recordings and synthetic maneuvers. The only results on MIT's data are the good/bad ones from its published pictures.

# MIT Maneuver Detection

[![Ask DeepWiki](https://img.shields.io/badge/Ask-DeepWiki-blue)](https://deepwiki.com/hsmahon/mit-maneuver-detection)

Finds, names and grades flight maneuvers in trajectory data, for the [MIT Maneuver ID challenge](https://maneuver-id.mit.edu) ([paper](https://arxiv.org/abs/2108.11503)).

## The groups

In the graph above, each dot is one maneuver, placed by t-SNE near others flown in a similar way. Only maneuvers in MIT's catalog are drawn: 1,388 of our 2,318 examples. Its color is the group we put it in, and the 61 grey dots are catalog maneuvers wrongly put in None. Dots with a black outline come from AuraFlight or NGAFID flights. Four of MIT's 18 maneuvers have no examples yet, and our data cannot tell MIT's two stalls apart, so they share a group.

The groups still include None, for flying that is not in the catalog. The graph leaves that flying out, so it does not show the times it was mistaken for a catalog maneuver.

Groups use nearest-centre assignment, as in K-means, but each centre is held at the average of that maneuver's examples. Letting K-means move the centres did worse: 78% of real examples landed in the right group, against 88% with the centres held (unseen pilots and flights).

### How the maneuvers relate

<p align="center">
  <img src="assets/family_tree.svg" alt="Family tree of 13 maneuver groups, with a typical flight path of each" width="100%">
</p>

The tree joins maneuvers that are flown alike, using the average of each one's examples. Each ribbon is the most typical flight we have. Loop, Chandelle, Lazy Eight and Cloverleaf are drawn from synthetic flights, so MIT's data may change where they sit. The percentages cover chance in who flew, not the choice of method: another common way of joining (complete linkage) keeps only 6 of the 12 joins.

```sh
uv run --frozen python src/cluster_page.py clusters.html
uv run --frozen python src/family_tree.py family_tree.svg
```

## Where this stands against the challenge

| [Challenge task](https://maneuver-id.mit.edu/challenges/) | Status |
| --- | --- |
| 1. Sort good from bad data | First version. One of its checks is tested on MIT's labels, through pictures. See below. |
| 2. Find and name maneuvers | Can report 12 of the 18 listed. Never reports Take-off, Straight-in Pattern, G-Awareness Exercise, Slow Flight, ELP or Vertical-S. |
| 3. Grade U, F, G or E | Relative ranks only. MIT defines U as unsafe; ours means far from the published procedure. |

Two cautions on the 88% above. The spin and stall examples are ones our own rules had already found, so they are easier than average. And centres built only from synthetic flights got 82% of six real maneuvers right, but just 34% of Barrel Rolls, so names that rest on synthetic flights alone (Loop, Cloverleaf, Lazy Eight) are unproven.

### Sorting good from bad

`src/sorties.py` checks each sortie against fixed limits: distance covered, jumps, and impossible speed, g, rotation or sideways force. Nothing is trained, and every "bad" comes with its reason.

**Against MIT's own labels.** The challenge's [starter code](https://github.com/Maneuver-Identification/danzhao_maneuverID_tasks) includes 2,746 overhead path pictures already sorted into good and bad. They show that nearly all of MIT's bad sorties barely move, staying within about 50 m. One rule, "bad if it covers less than 60 m", gives on held-out sessions:

| | Held-out result |
| --- | --- |
| Bad caught | 93 of 113 (82%) |
| Good kept | 1,072 of 1,075 (99.7%) |
| Balanced accuracy | 91% |

MIT describes straight lines as bad, but none of the 74 long, nearly straight paths in these pictures is labelled bad, so we only note them. The pictures do not show speed or attitude, so our other checks are still untested on MIT's data. The 2022 paper reports about 98% using the full data. We also found exact copies of the same picture under different session numbers, which a random split would put on both sides.

**Against damage we made ourselves.** On held-out real flights it kept 98% of 138 good ones. It caught every jump and spinning attitude, but only 76% of overspeeds, 72% of sudden direction changes and 49% of stuck attitude sensors.

```sh
uv run --frozen python src/evaluate_pictures.py          # about 20 minutes; the file says what it needs
uv run --frozen python src/evaluate_sorties.py --final
uv run --frozen python src/sorties.py data/mit/Sorted_v2/*/*.tsv --out data/sorted.csv
```

## Data

| Source | Used for |
| --- | --- |
| [Porto aerobatics](https://zenodo.org/records/6799260) | Named maneuvers marked Good or Bad |
| AuraFlight | Steep turns and chandelles with marked start and stop times |
| NGAFID | Stalls and spins near safety alerts |
| Synthetic | Maneuvers generated from published procedures |

No data or trained models are in this repo. `src/fetch_porto.py` downloads Porto. AuraFlight goes in `data/aura/`, NGAFID in `data/gats/` and MIT's data, once it arrives, in `data/mit/`.

## Running it

Needs [uv](https://docs.astral.sh/uv/) and the data above.

```sh
uv run --frozen python src/fetch_porto.py
uv run --frozen python src/evaluate_detect.py --fit   # train the detector, about 10 minutes
uv run --frozen python src/cluster.py --fit           # save the groups
uv run --frozen python src/label.py FILES --out DIR   # JSON, an HTML viewer per flight, and summary.csv
```

`src/test_flight.py` runs without any data; `src/test_mit.py` needs AuraFlight.

### Decisions API examples experiment

With the full Porto dataset in `data/porto/`, estimate tokens and cost without an API key:

```sh
uv run --frozen python src/decide.py --dry-run
```

This lists the example filenames by maneuver and held-out fold. The first of the
three examples is also the one-shot example. The five folds match the evaluator's
pilot-grouped split: each moving recording is tested once per variant, and its
examples only come from other folds. Per maneuver, examples are ordered by Good
before other grades, then distance to the training Good median duration (or the
training median if there are no Good examples), then filename.
The dry run approximates input tokens from request size and uses the standard
uncached [Decisions API rates](https://developers.openai.com/api/docs/guides/decisions#pricing-and-availability).
Typed answers have no output-token charge. Actual input usage can differ from the estimate.

With `OPENAI_API_KEY` set, run and score the variants:

```sh
for shots in 0 1 3; do
    uv run --frozen python src/decide.py --shots "$shots" || break
done
uv run --frozen python src/evaluate_decisions.py --shots 0 1 3
```

The comparison reports standalone decision accuracy (including by maneuver) as
a Markdown table. It does not train a stacked classifier on the few-shot outputs:
the training rows' predictions from other folds could contain examples from the
stacked classifier's held-out pilots. The original rules and trained-model
comparison is still available without `--shots`.

Letters (E, G, F, U) rank each maneuver against others in the same run. They are not instructor grades.

### Porto Decisions benchmarks

On **1,701 Porto recordings held out by pilot**, Decisions accuracy rose from
**56.1%** with definitions alone to **71.3%** with one real example and **75.0%**
with three. On the same recordings, rules scored **84.6%** and the Porto-trained
model scored **93.4%**. See the [full pilot-held-out comparison](results/porto-few-shot-decisions.md)
for the combined models and recording subsets.

In a separate benchmark on **832 trimmed Porto clips across six maneuvers**,
three synthetic examples per class scored **89.78%**, versus **82.33%** for the
reconstructed synthetic nearest-centre baseline. Barrel Roll improved from
**22.89%** to **85.54%**; Aileron Roll fell from **92.78%** to **80.41%**. The
reconstructed Barrel Roll baseline did not reproduce the **34%** reported
above. See the [synthetic benchmark details](results/porto-synthetic-few-shot-decisions.md).

![Overall accuracy by method for the pilot-held-out and trimmed Porto benchmarks](results/porto-benchmark-overall.png)

![Accuracy by maneuver for the real 0-, 1-, and 3-shot prompts and for the synthetic baseline and 3-shot prompt](results/porto-benchmark-by-maneuver.png)

Regenerate both charts from the published, cache-scored results with
`python src/plot_porto_benchmarks.py` in a Python environment with Matplotlib
(3.10.9 used here). No API key or flight data needed.

## License

The code is under the [MIT License](LICENSE), the same license as the challenge's [starter code](https://github.com/Maneuver-Identification). It does not cover the logos or any of the datasets, which keep their own terms.
