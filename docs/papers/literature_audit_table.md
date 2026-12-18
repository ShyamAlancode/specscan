# Paper 1 — Literature Audit Table (6 Hygiene Criteria)

> Compiled strictly from the **19 verified (`V`)** entries in `docs/papers/literature_log.csv` (with `Zhu 2026` excluded as `S` / `DO_NOT_USE`).

## Six Audit Criteria
1. **Fruit / Sample Count Reported:** Distinguishes physical fruit/sample count from scan/image count.
2. **Fruit-Level Split:** Ensures all scans/views/augmented copies of the same physical item stay on one side of train/test.
3. **In-Fold Preprocessing:** Fits scalers/feature selectors strictly inside training folds (no global scaling/selection leakage).
4. **Session / Batch Reported:** Documents acquisition session, harvest batch, or illumination drift.
5. **External Test Set:** Evaluates on an independent harvest, season, cultivar, or external batch.
6. **Code / Split Manifest Available:** Publicly releases code or exact split manifests.

## Empirical Fruit & Spectroscopy Studies Audited

| Study | Crop / Task | Physical Units vs Scans | Split Used | 1. Count | 2. Fruit Split | 3. In-Fold Prep | 4. Session | 5. External Test | 6. Code | Key Reported Number & Leakage Note |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Otto 2026** | Corn, Oils, Mango, Tecator (NIR/Raman) | 4 datasets (6,376 primary spectra) | Random vs structured + kNN canary | Yes | Yes | Yes | Yes | Yes | Yes | 36 contrasts: median $\Delta R^2=0.0170$ (mean $0.3290$) |
| **Anderson 2020** | Mango dry matter (NIR) | 11,691 spectra across 4 seasons | Seasons 1–3 cal vs Season 4 test | Yes | Yes | Yes | Yes | Yes | Yes | Independent 4th-season holdout benchmark |
| **Tang 2026** | Apple firmness & Brix (HSI) | 5,756 apples (3 seasons, 2 countries) | Within-cultivar random 80/18/2% | Yes | Yes | Partial | Yes | No | Partial | ViT Firmness $R^2=0.63$, Brix $R^2=0.75$ (leaks cultivar/season) |
| **Li 2026** | Longan pesticide + MRL (Vis-NIR) | 960 fruits (6 scans avg) + 80 field | Fruit-level 720/240 + 80 field | Yes | Yes | Unclear | Yes | Yes | No | CARS+CNN field: 98.75% type, 96.25% MRL |
| **Hu 2023** | Hami melon pesticides (VNIR+SWIR) | 200 melons × 4 views = 800 HSI | Random 5:1:2 across 800 images | Yes | No | Unclear | No | No | No | Fused 1D-CNN 94.00% (4 views/melon ungrouped) |
| **Dai 2025** | Kumquat pesticides (VNIR) | 760 fruits → 3,146 spectra | Random 7:3 + 5-fold CV | Yes | No | Unclear | No | No | No | 1D-ResNet 97% (~4.1 scans/fruit ungrouped) |
| **Ye 2022** | Grape pesticides (Vis-NIR/NIR) | 1,071 small clusters × 4 levels | Random 3:1:1 | Yes | Unclear | Unclear | No | No | No | ResNet >93% (Vis-NIR), LR >97% (NIR) |
| **Nazarloo 2021** | Tomato profenofos (VIS/NIR) | 180 tomato samples | Cal/pred split + CV | Yes | Unclear | Unclear | No | No | No | SMA + PLS-DA 90% cal / 91.66% pred |
| **Jiang 2019** | Apple pesticides (HSI) | 48 apples → 18,432 noisy images | Bootstrap 12,288/6,144 after noise | Yes | No | No | No | No | No | AlexNet-CNN 99.09% (severe augmentation-before-split leakage) |
| **Yaemsuk & Yammen 2024** | Basil & chili pesticides (AS7265x) | 40 market samples (56 × 100 repeats) | Repeated runs without batch holdout | Yes | No | N/A | No | No | No | >0.98 acc (100 repeated scans/sample) |
| **Das Gupta 2026** | Fruits-360 RGB benchmark | 200,201 frames / 667 videos | Official interleaved vs `recording_split` | Yes | Yes | Yes | Yes | Yes | Yes | ResNet-18 1-NN drops **98.0% → 59.0%** on unseen recordings |
| **Király & Tóth 2025** | 6 chemometric datasets | 40–2,206 samples | Kennard-Stone vs LOO/LMO vs ext | Yes | Yes | Yes | N/A | Yes | Yes | Quantifies Kennard-Stone + hyperparameter/variable leakage |

*(Foundational standards & reviews also verified in `literature_log.csv`: **Roomi 2023** [dataset], **Kapoor & Narayanan 2023** [294-paper taxonomy], **REFORMS 2024** [32-question checklist], **Passos 2026** [1D-CNN review], **Esbensen & Geladi 2010** [PPV], **Westad & Marini 2015** [validation tutorial], **He 2025** [pesticide spectroscopy review].)*
