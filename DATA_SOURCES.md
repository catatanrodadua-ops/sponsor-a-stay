# Data sources & research notes

Updated 2026-12-18 after downloading the real starter data from James's
joined Kaggle account (`catatanrodadua`). The live PetFinder.my website
was **not** scraped or queried, per competition rules. No competitor
code or copy was reused.

## Model feature notes (v4)

- Breed is used only as a coarse group: mixed/local dog (Breed1=307), domestic cat (Breed1 264-266, domestic long/medium/short hair), named-breed cross (Breed2 != 0), named breed, or not sure (population-average fractions). Exact breed identity / target encoding was tested and rejected: no grouped-CV gain.
- State is a Malaysian-state dropdown (codes from the starter state labels; five largest states get indicators, rest share "other"). State target encoding also gave no grouped-CV gain.
- Description contributes length only; text features and TF-IDF were tested and rejected on grouped CV. Photo content/sentiment/Pawpularity remain unused.

## Real starter data (now in use)

- Downloaded from the Kaggle competition
  https://www.kaggle.com/competitions/petfinder-ai-fur-good with James's
  account. Licence: Subject to Competition Rules — raw files are kept
  in `hidden_files/data/` only and are **not** redistributed in this
  package or any public repo. Only aggregate statistics and fitted
  model parameters are published.
- `train.csv`: 14,993 rows × 24 columns — Type, Name, Age, Breed1,
  Breed2, Gender, Color1–3, MaturitySize, FurLength, Vaccinated,
  Dewormed, Sterilized, Health, Quantity, Fee, State, RescuerID,
  VideoAmt, Description, PetID, PhotoAmt, AdoptionSpeed.
- `test.csv`: 3,972 rows × 23 columns (same minus AdoptionSpeed); no
  PetID overlap with train. Not used for training.
- Schema matches the predecessor PetFinder.my Adoption Prediction
  competition (Type 1=dog/2=cat; AdoptionSpeed 0=same day, 1=1–7 days,
  2=8–30, 3=31–90, 4=no adoption after 100 days), verified against the
  actual file. No photo files, sentiment JSON, or Pawpularity scores
  were included in the download, so those signals are not used.
- Target P(AdoptionSpeed ≥ 3), prevalence 49.7%. Full EDA is emitted by
  `train_model.py` into `metrics.json` (`eda` section) and summarised
  in README.md.

## Historical / synthetic notes

- v1–v2 were developed against a clearly-labelled synthetic dataset
  mimicking the public schema while the starter files sat behind the
  joined account. All synthetic metrics have been replaced by real-data
  metrics in v3; the synthetic generator remains only as a labelled
  fallback when no real `train.csv` is attached, and the demo then
  labels itself synthetic (`model.data_kind`).
- Public schema sources used earlier:
  https://www.kaggle.com/c/petfinder-adoption-prediction/data/
  https://www.tensorflow.org/tutorials/structured_data/preprocessing_layers
  https://auto.gluon.ai/1.0.0/tutorials/tabular/tabular-multimodal.html

## Real-world cost anchors (researched 2026-12-18)

The starter data has no cost fields, so the demo cost table (RM 6/day
cat, RM 9/day dog before size/health adjustments; vaccination RM 80,
deworming RM 30, sterilisation RM 150 cat / RM 250 dog) remains a
stated planning assumption. These published Malaysian figures anchor
where it sits; the demo table itself was not changed to match them:

| Figure | Value | Source |
|---|---|---|
| SPCA Selangor adoption package, cat | RM 280 (first vaccination, deworming, compulsory sterilisation, carrier) | VERIFIED on the official site, Adopt page: https://www.spca.org.my/what-you-can-do-to-help/adopt/ (checked 2026-12-18) |
| SPCA Selangor adoption package, dog | RM 350 (3 vaccinations, deworming, sterilisation) | VERIFIED, same official Adopt page (checked 2026-12-18) |
| SPCA Selangor monthly housing donation tier, cat | RM 250/month (≈RM 8.2/day) | SECONDARY SOURCE ONLY (akta.pro quoting spca.org.my). NOT found on the official spca.org.my site when checked 2026-12-18 — do not cite as an official price; withdrawn from the demo UI, writeup and README |
| SPCA Selangor monthly housing donation tier, dog | RM 415/month (≈RM 13.6/day) | Same secondary-only caveat; not on the official site per 2026-12-18 check, withdrawn from UI/writeup/README |
| Private-vet vaccination, cat | RM 40–80 per dose | VERIFIED in the article: Oyen, vet cost guide Malaysia 2026 (Feb 2026 guide): https://www.oyen.my/post/vet-cost-malaysia-2026 (checked 2026-12-18) |
| Private-vet vaccination, dog | RM 50–100 per dose | Same Oyen guide, verified in the article |
| Private-vet sterilisation, cat | RM 120–180 male, RM 150–250 female | Same Oyen guide, verified in the article |
| Private-vet sterilisation, dog | RM 180–300 male, RM 300–800 female | Same Oyen guide, verified in the article |
| Commercial boarding, basic | from ~RM 28/night cat, ~RM 35/night dog | VERIFIED at pet-malaysia.com: https://pet-malaysia.com/en/blog/pet-boarding-malaysia/ (their sources: Oyen/PetFamily/PetBacker 2026; checked 2026-12-18); commercial price, far above a shelter's internal cost |

Reading: the demo daily base (RM 6/RM 9) sits far below basic
commercial boarding (~RM 28/RM 35 a night); the one-off
vaccination/sterilisation figures sit
inside or below the private-vet ranges and below the SPCA adoption
packages. A sanity-check with a real shelter is still ideal before
claiming these as any specific shelter's costs.

## Limitations

- Historical listings, not live shelter data; no cost/fundraising fields
  exist in the starter data, so the demo cost table remains a stated
  planning assumption shelters can replace (anchored to the published
  figures above, not measured from a partner shelter).
- Health segment is thin (481 minor + 34 serious of 14,993).
- Speed 4 is censored (not adopted after 100 days); expected-days
  mapping caps it at a stated 120 days.
