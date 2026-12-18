# Data sources & research notes

Updated 2026-12-18 after downloading the real starter data from James's
joined Kaggle account (`catatanrodadua`). The live PetFinder.my website
was **not** scraped or queried, per competition rules. No competitor
code or copy was reused.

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

## Limitations

- Historical listings, not live shelter data; no cost/fundraising fields
  exist in the starter data, so the demo cost table remains a stated
  planning assumption shelters can replace.
- Health segment is thin (481 minor + 34 serious of 14,993).
- Speed 4 is censored (not adopted after 100 days); expected-days
  mapping caps it at a stated 120 days.
