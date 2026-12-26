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
> We are still awaiting the MIT Maneuver ID data. Everything here was built and tested on other public recordings and synthetic maneuvers, so no result below is a result on MIT's data.

# MIT Maneuver Detection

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
| 1. Sort good from bad data | First version, not yet run on MIT's data. See below. |
| 2. Find and name maneuvers | Can report 12 of the 18 listed. Never reports Take-off, Straight-in Pattern, G-Awareness Exercise, Slow Flight, ELP or Vertical-S. |
| 3. Grade U, F, G or E | Relative ranks only. MIT defines U as unsafe; ours means far from the published procedure. |

Two cautions on the 88% above. The spin and stall examples are ones our own rules had already found, so they are easier than average. And centres built only from synthetic flights got 82% of six real maneuvers right, but just 34% of Barrel Rolls, so names that rest on synthetic flights alone (Loop, Cloverleaf, Lazy Eight) are unproven.

### Sorting good from bad

`src/sorties.py` checks each sortie against fixed physical limits: jumps, straight lines, impossible speed, g, rotation or sideways force, and too little time at flying speed. Nothing is trained, and every "bad" comes with its reason.

We tested it on real flights and copies we damaged ourselves. On flights and pilots not used to choose the limits, it kept 96% of 138 good flights (91% of the NGAFID ones). It caught all of the straight lines, jumps, spinning and barely moving sorties, but only 76% of the overspeeds, 73% of the sudden direction changes and 67% of the stuck attitude sensors.

This is our own idea of bad data. MIT's sorties were sorted by eye, so expect different numbers there. The 2022 paper reports about 98% on MIT's data.

```sh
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

Letters (E, G, F, U) rank each maneuver against others in the same run. They are not instructor grades.

## License

The code is under the [MIT License](LICENSE), the same license as the challenge's [starter code](https://github.com/Maneuver-Identification). It does not cover the logos or any of the datasets, which keep their own terms.
