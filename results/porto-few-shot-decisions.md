# Porto few-shot Decisions results

Model: `gpt-6-luna` via `/v1/decisions`. Each moving recording from
[Porto v1](https://zenodo.org/records/6799260) was scored once per variant.
All 1,702 aircraft-state files were verified against the original Zenodo
checksums; the existing motion filter retained 1,701.
The five grouped folds hold out entire pilots. In each fold, exemplars come
only from training pilots; selection favors Good and then duration closest
to the training Good median (all training grades if no Good clips exist).
Filenames break ties; one-shot uses the first three-shot exemplar.

## Accuracy

On these recordings, one example per maneuver raised overall accuracy from
56.1% to 71.3%, and three raised it to 75.0%. Both few-shot variants scored
worse than definitions alone on Hammerhead, Immelmann, and SteepCurve.
These are observed accuracies on this split, not uncertainty estimates.

| Accuracy | Recordings | 0-shot | 1-shot | 3-shot |
| --- | ---: | ---: | ---: | ---: |
| All | 1701 | 56.1% | 71.3% | 75.0% |
| Aerobatic | 905 | 69.3% | 77.1% | 83.1% |
| Good | 1390 | 58.6% | 75.4% | 78.6% |
| Bad | 311 | 45.3% | 53.1% | 59.2% |
| Approach | 74 | 14.9% | 86.5% | 83.8% |
| CanopyRoll | 83 | 83.1% | 88.0% | 86.7% |
| Climb | 128 | 74.2% | 96.1% | 96.1% |
| CubanEight | 56 | 98.2% | 94.6% | 98.2% |
| HalfCubanEight | 177 | 59.9% | 83.6% | 87.0% |
| Hammerhead | 53 | 49.1% | 32.1% | 34.0% |
| Immelmann | 205 | 93.2% | 64.4% | 83.9% |
| Landing | 107 | 10.3% | 71.0% | 87.9% |
| Roll | 97 | 11.3% | 77.3% | 74.2% |
| Split-S | 214 | 79.0% | 89.3% | 91.6% |
| SteepCurve | 390 | 49.5% | 42.8% | 39.0% |
| Tailslide | 20 | 0.0% | 45.0% | 65.0% |
| TaxiRun&TakeOff | 97 | 18.6% | 87.6% | 95.9% |

## Compared with rules and trained models

All rows use the same 1,701 recordings and, for methods that train or use
examples, the same five held-out pilot folds. The original comparison was
rerun with the cached 0-shot decisions; the 3-shot average reused cached
3-shot decisions. No new API calls were needed.

| Method | All | Aerobatic | Good | Bad |
| --- | ---: | ---: | ---: | ---: |
| Rules | 84.6% | 78.6% | 91.1% | 55.6% |
| Trained to imitate rules | 86.1% | 80.6% | 92.2% | 58.8% |
| Trained to imitate rules + 0-shot (average) | 88.2% | 83.1% | 93.8% | 63.0% |
| Trained on Porto | 93.4% | 90.4% | 97.0% | 77.5% |
| Trained on Porto + 0-shot (average) | 91.0% | 88.1% | 95.0% | 73.0% |
| Trained on Porto + 0-shot (as features) | 92.9% | 89.9% | 96.6% | 76.5% |
| Trained on Porto + 3-shot (average) | 90.8% | 88.2% | 94.7% | 73.0% |
| Decision model, 0-shot | 56.1% | 69.3% | 58.6% | 45.3% |
| Decision model, 1-shot | 71.3% | 77.1% | 75.4% | 53.1% |
| Decision model, 3-shot | 75.0% | 83.1% | 78.6% | 59.2% |

Three-shot beat the rules on aerobatic and Bad recordings but not overall.
The Porto-trained model still led every group, and averaging it with three-shot
predictions lowered overall accuracy from 93.4% to 90.8%.

The fixed equal-weight average uses no fitted weights, and neither input uses
the test pilot's recordings for training or examples. Three-shot stacking was
not scored: cached predictions for an outer fold's training rows can contain
examples from that fold's held-out pilots, so stacking needs fresh fold-specific
training predictions.

## API usage and cost

The offline dry run estimated 0-shot $0.1211, 1-shot $0.5086, 3-shot $1.2272.
The table below uses the API's measured usage.

| Variant | Requests | Refusals | Input tokens | Cached input | Cache-write tokens | Output tokens | USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-shot | 1,701 | 2 | 1,187,025 | 0 | 6,803 | 0 | $0.1189 |
| 1-shot | 1,701 | 0 | 5,925,190 | 96,626 | 4,979,765 | 0 | $0.7083 |
| 3-shot | 1,947 | 0 | 16,780,182 | 2,404,154 | 13,404,475 | 0 | $1.7968 |

Total: **$2.6239** at standard [Decisions API rates](https://developers.openai.com/api/docs/guides/decisions#pricing-and-availability), calculated from API-reported usage rather than an invoice.
The 3-shot run was resumed after a request exhausted retries. Cost includes 246
successful responses that were billed but had not been saved to the prediction cache.
Refusals count as incorrect. The table is standalone decision-model
accuracy; it is not a test of using decisions as features for a second model.

## Example IDs

These are the Porto CSV filenames in selection order for each held-out fold.
The corresponding descriptions were sent verbatim with their dataset labels.

```text
Fold 1: 333 recordings, held-out pilots 02, 11, 17, 19, 25
  TaxiRun&TakeOff: 2022-03-15T11-37-51_TaxiRun&TakeOff_A_03_01_Good.csv, 2022-03-15T19-01-56_TaxiRun&TakeOff_A_01_02_Good.csv, 2022-03-17T15-23-35_TaxiRun&TakeOff_A_08_01_Good.csv
  Landing: 2022-04-02T16-18-50_Landing_A_03_02_Good.csv, 2022-03-27T20-00-59_Landing_A_05_03_Good.csv, 2022-03-27T19-56-55_Landing_A_05_03_Good.csv
  Approach: 2022-04-01T16-56-25_Approach_A_22_01_Good.csv, 2022-04-01T16-41-52_Approach_A_22_01_Good.csv, 2022-03-27T17-25-31_Approach_A_18_02_Good.csv
  Climb: 2022-03-23T15-47-47_Climb_A_13_01_Good.csv, 2022-03-23T15-51-12_Climb_A_13_01_Good.csv, 2022-03-23T16-41-17_Climb_A_14_01_Good.csv
  SteepCurve: 2022-03-17T18-49-48_SteepCurve_A_10_01_Good.csv, 2022-03-21T17-10-01_SteepCurve_A_05_02_Good.csv, 2022-03-30T11-34-05_SteepCurve_A_20_01_Good.csv
  Immelmann: 2022-03-22T15-37-35_Immelmann_A_12_01_Good.csv, 2022-03-23T16-42-14_Immelmann_A_14_01_Good.csv, 2022-04-01T17-43-04_Immelmann_A_23_01_Good.csv
  Split-S: 2022-03-26T19-59-37_Split-S_A_18_01_Good.csv, 2022-03-30T11-24-07_Split-S_A_20_01_Good.csv, 2022-04-01T17-44-01_Split-S_A_23_01_Good.csv
  HalfCubanEight: 2022-03-23T15-36-29_HalfCubanEight_A_13_01_Good.csv, 2022-03-31T15-40-15_HalfCubanEight_A_14_02_Good.csv, 2022-04-01T16-53-13_HalfCubanEight_A_22_01_Good.csv
  CubanEight: 2022-03-21T17-05-48_CubanEight_A_05_02_Good.csv, 2022-03-15T13-12-01_CubanEight_A_04_01_Good.csv, 2022-03-23T15-39-16_CubanEight_A_13_01_Good.csv
  Roll: 2022-03-25T15-17-14_Roll_A_16_01_Good.csv, 2022-04-01T11-33-00_Roll_A_21_01_Good.csv, 2022-04-05T17-46-25_Roll_A_14_03_Good.csv
  CanopyRoll: 2022-03-15T11-56-26_CanopyRoll_A_03_01_Good.csv, 2022-03-23T16-14-15_CanopyRoll_A_14_01_Good.csv, 2022-03-15T12-01-00_CanopyRoll_A_03_01_Good.csv
  Hammerhead: 2022-03-17T14-47-54_Hammerhead_A_07_01_Good.csv, 2022-03-23T16-51-16_Hammerhead_A_14_01_Good.csv, 2022-03-17T14-46-39_Hammerhead_A_07_01_Good.csv
  Tailslide: 2022-04-01T11-44-20_Tailslide_A_21_01_Good.csv, 2022-04-01T11-42-36_Tailslide_A_21_01_Bad.csv, 2022-04-01T11-45-50_Tailslide_A_21_01_Bad.csv
Fold 2: 342 recordings, held-out pilots 06, 08, 14, 16, 23
  TaxiRun&TakeOff: 2022-04-02T15-55-49_TaxiRun&TakeOff_A_03_02_Good.csv, 2022-03-15T13-20-50_TaxiRun&TakeOff_A_04_01_Good.csv, 2022-03-21T16-46-50_TaxiRun&TakeOff_A_05_02_Good.csv
  Landing: 2022-03-27T19-56-55_Landing_A_05_03_Good.csv, 2022-03-27T20-00-59_Landing_A_05_03_Good.csv, 2022-04-02T16-18-50_Landing_A_03_02_Good.csv
  Approach: 2022-03-15T11-33-29_Approach_A_02_01_Good.csv, 2022-03-31T16-53-41_Approach_A_19_02_Good.csv, 2022-03-15T19-20-27_Approach_A_01_02_Good.csv
  Climb: 2022-03-15T13-42-18_Climb_A_05_01_Good.csv, 2022-04-03T17-46-45_Climb_A_01_04_Good.csv, 2022-03-23T15-17-55_Climb_A_13_01_Good.csv
  SteepCurve: 2022-04-02T16-24-55_SteepCurve_A_03_02_Good.csv, 2022-04-03T18-09-44_SteepCurve_A_04_03_Good.csv, 2022-04-08T18-20-11_SteepCurve_A_25_01_Good.csv
  Immelmann: 2022-03-24T15-33-57_Immelmann_A_15_01_Good.csv, 2022-03-27T18-15-13_Immelmann_A_18_03_Good.csv, 2022-04-01T16-49-23_Immelmann_A_22_01_Good.csv
  Split-S: 2022-03-24T15-32-45_Split-S_A_15_01_Good.csv, 2022-03-25T16-32-31_Split-S_A_17_01_Good.csv, 2022-03-29T11-16-43_Split-S_A_19_01_Good.csv
  HalfCubanEight: 2022-03-17T17-37-15_HalfCubanEight_A_09_01_Good.csv, 2022-03-27T17-56-02_HalfCubanEight_A_02_02_Good.csv, 2022-03-30T11-39-36_HalfCubanEight_A_20_01_Good.csv
  CubanEight: 2022-03-15T13-12-01_CubanEight_A_04_01_Good.csv, 2022-03-23T15-39-16_CubanEight_A_13_01_Good.csv, 2022-03-21T17-05-48_CubanEight_A_05_02_Good.csv
  Roll: 2022-03-15T11-23-08_Roll_A_02_01_Good.csv, 2022-03-21T16-29-44_Roll_A_05_02_Good.csv, 2022-03-21T16-30-13_Roll_A_05_02_Good.csv
  CanopyRoll: 2022-03-15T12-00-34_CanopyRoll_A_03_01_Good.csv, 2022-03-17T17-19-51_CanopyRoll_A_09_01_Good.csv, 2022-03-24T15-21-27_CanopyRoll_A_15_01_Good.csv
  Hammerhead: 2022-03-17T14-52-14_Hammerhead_A_07_01_Good.csv, 2022-03-29T11-43-31_Hammerhead_A_19_01_Good.csv, 2022-03-17T14-51-03_Hammerhead_A_07_01_Good.csv
  Tailslide: 2022-04-01T11-44-20_Tailslide_A_21_01_Good.csv, 2022-04-01T11-42-36_Tailslide_A_21_01_Bad.csv, 2022-04-01T11-45-50_Tailslide_A_21_01_Bad.csv
Fold 3: 348 recordings, held-out pilots 04, 09, 13, 18, 20
  TaxiRun&TakeOff: 2022-03-15T19-01-56_TaxiRun&TakeOff_A_01_02_Good.csv, 2022-03-23T23-20-46_TaxiRun&TakeOff_A_01_01_Good.csv, 2022-03-31T16-15-06_TaxiRun&TakeOff_A_19_02_Good.csv
  Landing: 2022-03-27T19-56-55_Landing_A_05_03_Good.csv, 2022-03-27T20-00-59_Landing_A_05_03_Good.csv, 2022-04-02T16-18-50_Landing_A_03_02_Good.csv
  Approach: 2022-04-01T16-56-25_Approach_A_22_01_Good.csv, 2022-04-01T16-41-52_Approach_A_22_01_Good.csv, 2022-03-31T15-45-06_Approach_A_14_02_Good.csv
  Climb: 2022-04-01T16-27-18_Climb_A_22_01_Good.csv, 2022-04-03T17-46-45_Climb_A_01_04_Good.csv, 2022-04-02T17-26-38_Climb_A_01_03_Good.csv
  SteepCurve: 2022-03-23T23-15-27_SteepCurve_A_01_01_Good.csv, 2022-04-01T11-17-30_SteepCurve_A_21_01_Good.csv, 2022-04-01T11-24-10_SteepCurve_A_21_01_Good.csv
  Immelmann: 2022-03-15T19-08-23_Immelmann_A_01_02_Good.csv, 2022-03-23T23-14-16_Immelmann_A_01_01_Good.csv, 2022-03-31T16-49-58_Immelmann_A_19_02_Good.csv
  Split-S: 2022-03-24T15-32-45_Split-S_A_15_01_Good.csv, 2022-03-25T15-32-53_Split-S_A_16_01_Good.csv, 2022-03-25T16-32-31_Split-S_A_17_01_Good.csv
  HalfCubanEight: 2022-03-31T16-10-40_HalfCubanEight_A_19_02_Good.csv, 2022-03-31T16-51-05_HalfCubanEight_A_19_02_Good.csv, 2022-04-01T16-53-13_HalfCubanEight_A_22_01_Good.csv
  CubanEight: 2022-03-23T16-35-27_CubanEight_A_14_01_Good.csv, 2022-03-24T15-39-31_CubanEight_A_15_01_Good.csv, 2022-03-29T11-41-15_CubanEight_A_19_01_Good.csv
  Roll: 2022-03-15T11-40-56_Roll_A_03_01_Good.csv, 2022-03-15T11-41-41_Roll_A_03_01_Good.csv, 2022-03-21T16-30-13_Roll_A_05_02_Good.csv
  CanopyRoll: 2022-03-15T12-03-16_CanopyRoll_A_03_01_Good.csv, 2022-03-15T11-56-26_CanopyRoll_A_03_01_Good.csv, 2022-03-23T16-14-15_CanopyRoll_A_14_01_Good.csv
  Hammerhead: 2022-03-17T14-47-54_Hammerhead_A_07_01_Good.csv, 2022-03-23T16-51-16_Hammerhead_A_14_01_Good.csv, 2022-03-17T14-46-39_Hammerhead_A_07_01_Good.csv
  Tailslide: 2022-04-01T11-44-20_Tailslide_A_21_01_Good.csv, 2022-04-01T11-42-36_Tailslide_A_21_01_Bad.csv, 2022-04-01T11-45-50_Tailslide_A_21_01_Bad.csv
Fold 4: 343 recordings, held-out pilots 01, 07, 10, 21, 24
  TaxiRun&TakeOff: 2022-04-01T17-24-48_TaxiRun&TakeOff_A_23_01_Good.csv, 2022-04-02T15-55-49_TaxiRun&TakeOff_A_03_02_Good.csv, 2022-03-15T13-20-50_TaxiRun&TakeOff_A_04_01_Good.csv
  Landing: 2022-03-23T15-49-42_Landing_A_13_01_Good.csv, 2022-03-31T16-55-53_Landing_A_19_02_Good.csv, 2022-03-26T20-17-21_Landing_A_18_01_Good.csv
  Approach: 2022-03-15T13-24-04_Approach_A_04_01_Good.csv, 2022-03-27T19-55-05_Approach_A_05_03_Good.csv, 2022-03-31T15-45-06_Approach_A_14_02_Good.csv
  Climb: 2022-03-23T16-10-58_Climb_A_14_01_Good.csv, 2022-04-02T16-00-46_Climb_A_03_02_Good.csv, 2022-04-05T17-14-11_Climb_A_14_03_Good.csv
  SteepCurve: 2022-04-02T16-24-55_SteepCurve_A_03_02_Good.csv, 2022-04-03T18-09-44_SteepCurve_A_04_03_Good.csv, 2022-04-05T17-30-35_SteepCurve_A_14_03_Good.csv
  Immelmann: 2022-03-15T18-25-04_Immelmann_A_06_01_Good.csv, 2022-03-24T15-33-57_Immelmann_A_15_01_Good.csv, 2022-03-26T20-01-32_Immelmann_A_18_01_Good.csv
  Split-S: 2022-03-26T20-15-52_Split-S_A_18_01_Good.csv, 2022-03-31T16-20-18_Split-S_A_19_02_Good.csv, 2022-04-01T16-38-16_Split-S_A_22_01_Good.csv
  HalfCubanEight: 2022-03-31T16-10-40_HalfCubanEight_A_19_02_Good.csv, 2022-03-31T16-51-05_HalfCubanEight_A_19_02_Good.csv, 2022-04-01T16-53-13_HalfCubanEight_A_22_01_Good.csv
  CubanEight: 2022-03-24T15-39-31_CubanEight_A_15_01_Good.csv, 2022-03-23T16-35-27_CubanEight_A_14_01_Good.csv, 2022-03-25T15-37-54_CubanEight_A_16_01_Good.csv
  Roll: 2022-03-15T11-40-56_Roll_A_03_01_Good.csv, 2022-03-15T11-41-41_Roll_A_03_01_Good.csv, 2022-03-21T16-30-13_Roll_A_05_02_Good.csv
  CanopyRoll: 2022-03-15T11-56-26_CanopyRoll_A_03_01_Good.csv, 2022-03-23T16-14-15_CanopyRoll_A_14_01_Good.csv, 2022-03-15T12-01-00_CanopyRoll_A_03_01_Good.csv
  Hammerhead: 2022-03-23T16-51-16_Hammerhead_A_14_01_Good.csv, 2022-03-24T15-50-13_Hammerhead_A_15_01_Good.csv, 2022-03-23T16-57-59_Hammerhead_A_14_01_Good.csv
  Tailslide: 2022-03-15T11-46-06_Tailslide_A_03_01_Bad.csv, 2022-03-29T11-46-50_Tailslide_A_19_01_Bad.csv, 2022-03-15T13-59-58_Tailslide_A_05_01_Bad.csv
Fold 5: 335 recordings, held-out pilots 03, 05, 12, 15, 22
  TaxiRun&TakeOff: 2022-03-15T13-20-50_TaxiRun&TakeOff_A_04_01_Good.csv, 2022-04-01T17-24-48_TaxiRun&TakeOff_A_23_01_Good.csv, 2022-04-03T17-25-00_TaxiRun&TakeOff_A_18_05_Good.csv
  Landing: 2022-03-26T20-17-21_Landing_A_18_01_Good.csv, 2022-03-31T16-55-53_Landing_A_19_02_Good.csv, 2022-03-23T15-49-42_Landing_A_13_01_Good.csv
  Approach: 2022-04-03T17-36-23_Approach_A_18_05_Good.csv, 2022-03-30T11-46-52_Approach_A_20_01_Good.csv, 2022-04-03T18-41-35_Approach_A_24_01_Good.csv
  Climb: 2022-03-23T15-47-47_Climb_A_13_01_Good.csv, 2022-03-27T17-16-27_Climb_A_18_02_Good.csv, 2022-03-23T15-51-12_Climb_A_13_01_Good.csv
  SteepCurve: 2022-03-23T16-11-15_SteepCurve_A_14_01_Good.csv, 2022-03-29T11-48-03_SteepCurve_A_19_01_Good.csv, 2022-04-03T17-09-08_SteepCurve_A_18_05_Good.csv
  Immelmann: 2022-03-15T18-25-04_Immelmann_A_06_01_Good.csv, 2022-03-27T18-15-13_Immelmann_A_18_03_Good.csv, 2022-03-31T15-49-40_Immelmann_A_14_02_Good.csv
  Split-S: 2022-03-25T15-32-53_Split-S_A_16_01_Good.csv, 2022-03-25T16-32-31_Split-S_A_17_01_Good.csv, 2022-03-29T11-16-43_Split-S_A_19_01_Good.csv
  HalfCubanEight: 2022-03-23T15-36-29_HalfCubanEight_A_13_01_Good.csv, 2022-03-29T11-36-25_HalfCubanEight_A_19_01_Good.csv, 2022-03-31T15-40-15_HalfCubanEight_A_14_02_Good.csv
  CubanEight: 2022-03-15T13-12-01_CubanEight_A_04_01_Good.csv, 2022-03-23T15-39-16_CubanEight_A_13_01_Good.csv, 2022-03-29T11-40-31_CubanEight_A_19_01_Good.csv
  Roll: 2022-03-23T15-32-09_Roll_A_13_01_Good.csv, 2022-03-25T15-17-14_Roll_A_16_01_Good.csv, 2022-04-01T11-33-00_Roll_A_21_01_Good.csv
  CanopyRoll: 2022-03-25T15-18-21_CanopyRoll_A_16_01_Good.csv, 2022-03-25T15-18-41_CanopyRoll_A_16_01_Good.csv, 2022-03-27T17-07-43_CanopyRoll_A_18_02_Good.csv
  Hammerhead: 2022-03-23T16-57-59_Hammerhead_A_14_01_Good.csv, 2022-03-17T14-47-54_Hammerhead_A_07_01_Good.csv, 2022-03-23T16-51-16_Hammerhead_A_14_01_Good.csv
  Tailslide: 2022-04-01T11-44-20_Tailslide_A_21_01_Good.csv, 2022-04-01T11-42-36_Tailslide_A_21_01_Bad.csv, 2022-04-01T11-45-50_Tailslide_A_21_01_Bad.csv
```
