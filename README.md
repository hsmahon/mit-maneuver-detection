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

In the graph above, each dot is one maneuver, placed by t-SNE near others flown in a similar way. Its color is its group: one of the 18 maneuvers in MIT's catalog, or None. Dots with a black outline come from AuraFlight or NGAFID flights. Four maneuvers have no examples yet, and our data cannot tell MIT's two stalls apart, so they share a group.

Groups use nearest-centre assignment, as in K-means, but each centre is held at the average of that maneuver's examples. Letting K-means move the centres did worse: 78% of real examples landed in the right group, against 88% with the centres held (unseen pilots and flights).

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
