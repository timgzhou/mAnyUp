| Dataset | Label (metric) | Samples (train / val / test) | Modality | Bands | Timesteps per sample | Cadence | Given to the model as |
|---|---|---|---|---|---|---|---|
| **PASTIS-R** | crop type, 19 classes (mIoU) | 2,433 patches, 128 px; 5,820 / 1,928 / 1,984 tiles of 64 px | **Sentinel-2 L2A** | 10 bands | 38–61 (median 46) dates | irregular, own dates | 4 seasons → 12 monthly means → single dates |
|  |  |  | **Sentinel-1 ascending** | VV, VH, VV−VH | 65–71 (median 71) dates | irregular, own dates | 4 seasons → 12 monthly means → single dates |
|  |  |  | Sentinel-1 descending | VV, VH, VV−VH | 69–70 (median 70) dates | irregular, own dates | — |
| **PLANTEUR** | tropical crop type, 8 classes (mIoU) | 2,750 patches, 128 px; 7,584 / 1,644 / 1,772 tiles of 64 px | **Sentinel-2 L2A** | 10 bands | 40–150 (median 87) dates | irregular, own dates | 4 seasons → 12 monthly means (2019) → single dates |
|  |  |  | **Sentinel-1 RTC, both orbits** | VV, VH (linear → dB) | 40–150 (median 123) dates | irregular, own dates | 4 seasons → 12 monthly means (2019) → single dates |
|  |  |  | Landsat-8 L1 (+ panchromatic) | 10 bands at 20 m (+ B8 at 10 m) | 28–61 (median 30) dates | irregular, 16-day | — |
|  |  |  | S2 / S1 / Landsat monthly mosaics | as above | 12 months | least-cloudy scene per 30 days, 2019 | — |
|  |  |  | Embeddings (AlphaEarth, Tessera, OlmoEarth) | 64–128 dims | static | annual, 2019 | — |
| **BioMassters** | above-ground biomass, t/ha (RMSE) | 8,513 chips, 256 px; 64,032 / 27,808 / 44,368 tiles of 64 px | **Sentinel-2 L2A** | 10 bands | 5–12 (median 11) months | monthly composites, Sep–Aug | 4 seasons → 12 months (no dates in the release) |
|  |  |  | **Sentinel-1 ascending** | VV, VH | 12 months | monthly composites, Sep–Aug | 4 seasons → 12 months |
|  |  |  | Sentinel-1 descending | VV, VH | ≤ 12 months | monthly composites | — |
|  |  |  | S2 cloud probability | 1 | as Sentinel-2 | monthly | — |
| **GEOID-Flood** | flood tracking: dry / permanent water / flood (3-class mIoU and mean boundary IoU on the labelled date) | 5,073 / 480 / 1,381 quadrants of 512 px (dense series) | **Sentinel-1 RTC same-orbit series (ours, Planetary Computer)** | VV, VH | monthly (train): 9–13 (median 13) passes, every ~30 d; dense (test): 12–14 (median 14) passes, every ~6 d; windows of 8 | passes of the post scene's relative orbit | coarse S64 / S128 on every timestep → selected S32 / S64 crops |
|  |  |  | Sentinel-1 GRD | VV, VH | 2 (pre, post) | event pair | — (earlier pre/post baseline only) |
|  |  |  | Sentinel-1 RTC | VV, VH | 2 (pre, post) | event pair | — |
|  |  |  | Sentinel-2 L2A | multispectral | 1 (pre-event) | composite | — |
|  |  |  | Copernicus GLO-30 DEM | 1 | static | — | — |
| **YieldSAT** | crop yield, t/ha (pixel RMSE) | 2,173 field-seasons; 8,703 / 1,088 / 1,081 tiles of 64 px | **Sentinel-2 L2A, every acquisition** | 12 bands (+ SCL) | 11–153 (median 41) dates | irregular, seeding → harvest | 8 seasons → 24 monthly clear-pixel means → single dates |
|  |  |  | Sentinel-2 L2A, ML-ready | 12 bands | 24 month slots, 3–13 (median 7) filled | one date per month slot | — (fixed-resolution baselines only) |
|  |  |  | Soil properties | 8 layers | static | — | — |
|  |  |  | DEM + terrain derivatives | 5 layers | static | — | — |
|  |  |  | Weather (per field) | 4 variables | daily | daily | — |

Bold: the modalities the models read. Timesteps are per sample, counted from the data (minimum–maximum, median). "Given to the model as": the coarse ps16 level → the finer levels crops are taken from.
