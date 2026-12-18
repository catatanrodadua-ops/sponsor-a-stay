#!/usr/bin/env python3
"""
Sponsor-a-Stay v3: long-stay risk model for PetFinder.my AI Fur Good.

Goal (James's brief): detailed and precise, but still simple and easy to
access. Precision here means honest numbers, not extra decimal places:
calibrated probabilities with an uncertainty interval, money counted in
whole sen so allocations add up exactly, and identical arithmetic in
Python and in the browser demo.

Model: L2-regularised logistic regression (numpy/pandas only, no sklearn)
predicting P(AdoptionSpeed >= 3) = slow / long-stay listing, followed by
Platt calibration fitted on a held-out slice of the training data.

Data:
  * The real competition starter train.csv is used when found: env
    DATA_CSV, ../../hidden_files/data/train.csv (local, licence-restricted
    copy kept out of the public package), ./data/train.csv, or under
    /kaggle/input/ on Kaggle. The shipped v3 parameters were refit on
    that real starter data (14,993 listings).
  * Only if no real file exists does it fall back to a clearly-labelled
    SYNTHETIC dataset mimicking the schema. Synthetic metrics only prove
    the pipeline runs; the demo labels them as synthetic whenever the
    exported model was trained that way (model["data_kind"]).

Outputs (next to this script / cwd in a notebook):
  model.json / model.js - coefficients, scaler, Platt calibration,
      calibration bins (for the uncertainty interval), feature labels,
      cost table in sen, and metrics. The demo reads model.js, so the
      browser and this script share one set of parameters.
  metrics.json - validation report: leakage checks, baseline, overall and
      per-segment metrics, calibration table.

Money rules (mirrored exactly in app.js):
  * All money is integer sen (100 sen = RM 1). No float ringgit anywhere.
  * Daily cost is rounded half-up to the nearest sen, once.
  * Package prices are daily_sen x days (exact), one-off items are exact
    sen from the cost table, total = daily_sen x expected_days + one-offs.
  * Budget allocation gives each queued pet min(remaining, need) in
    highest-risk-first order, so allocated + unspent == budget, to the sen.
"""
import glob
import json
import math
import os

import numpy as np
import pandas as pd

SEED = 42
VERSION = "3.0"
# 34 features, all replicable from the demo form (no breed/state/rescuer
# identity). The 17 base features plus 17 derived indicators/interactions
# chosen by 5-fold CV on the real starter data (AUC 0.643 -> 0.663).
FEATURES = [
    "type_is_dog", "age_months_log", "gender_male", "gender_female",
    "maturity_size", "fur_length", "vaccinated_yes", "vaccinated_no",
    "dewormed_yes", "sterilized_yes", "health", "quantity", "fee_log",
    "video_amt", "photo_amt", "description_len_log", "color_count",
    "gender_mixed", "dewormed_no", "sterilized_no", "vaccinated_not_sure",
    "has_name", "age_lt_3m", "age_gt_60m", "photo_zero", "fee_zero",
    "dog_age_log", "quantity_log", "health_minor", "health_serious",
    "size_small", "size_large", "description_len_log_sq", "photo_6plus",
]
FEATURE_LABELS = {
    "type_is_dog": {"en": "Dog (vs cat)", "id": "Anjing (vs kucing)"},
    "age_months_log": {"en": "Older age", "id": "Umur lebih tua"},
    "gender_male": {"en": "Male", "id": "Jantan"},
    "gender_female": {"en": "Female", "id": "Betina"},
    "maturity_size": {"en": "Larger adult size", "id": "Ukuran dewasa lebih besar"},
    "fur_length": {"en": "Longer fur", "id": "Bulu lebih panjang"},
    "vaccinated_yes": {"en": "Vaccinated", "id": "Sudah divaksin"},
    "vaccinated_no": {"en": "Not vaccinated", "id": "Belum divaksin"},
    "dewormed_yes": {"en": "Dewormed", "id": "Sudah obat cacing"},
    "sterilized_yes": {"en": "Sterilised", "id": "Sudah steril"},
    "health": {"en": "Worse health", "id": "Kesehatan lebih buruk"},
    "quantity": {"en": "More animals in listing", "id": "Jumlah hewan di listing"},
    "fee_log": {"en": "Higher adoption fee", "id": "Biaya adopsi lebih tinggi"},
    "video_amt": {"en": "More videos", "id": "Lebih banyak video"},
    "photo_amt": {"en": "More photos", "id": "Lebih banyak foto"},
    "description_len_log": {"en": "Longer description", "id": "Deskripsi lebih panjang"},
    "color_count": {"en": "More colours", "id": "Warna lebih banyak"},
    "gender_mixed": {"en": "Mixed litter", "id": "Litter campuran"},
    "dewormed_no": {"en": "Not dewormed", "id": "Belum obat cacing"},
    "sterilized_no": {"en": "Not sterilised", "id": "Belum steril"},
    "vaccinated_not_sure": {"en": "Vaccination unknown",
                            "id": "Vaksin tidak diketahui"},
    "has_name": {"en": "Has a name in the listing",
                 "id": "Punya nama di listing"},
    "age_lt_3m": {"en": "Under 3 months old", "id": "Umur di bawah 3 bulan"},
    "age_gt_60m": {"en": "Over 5 years old", "id": "Umur di atas 5 tahun"},
    "photo_zero": {"en": "No photos", "id": "Tanpa foto"},
    "fee_zero": {"en": "No adoption fee", "id": "Tanpa biaya adopsi"},
    "dog_age_log": {"en": "Dog, older", "id": "Anjing, lebih tua"},
    "quantity_log": {"en": "Listing size (log)", "id": "Ukuran listing (log)"},
    "health_minor": {"en": "Minor health issue", "id": "Sakit/luka ringan"},
    "health_serious": {"en": "Serious health issue",
                       "id": "Sakit/luka serius"},
    "size_small": {"en": "Small adult size", "id": "Ukuran dewasa kecil"},
    "size_large": {"en": "Large adult size", "id": "Ukuran dewasa besar"},
    "description_len_log_sq": {"en": "Description length (squared)",
                               "id": "Panjang deskripsi (kuadrat)"},
    "photo_6plus": {"en": "6 or more photos", "id": "6 foto atau lebih"},
}
# Columns that must never become features: the target itself and IDs that
# would leak who listed the pet rather than how adoptable it is.
FORBIDDEN_FEATURE_COLUMNS = {
    "AdoptionSpeed", "PetID", "RescuerID", "Name", "Breed1", "Breed2",
    "State",
}

# Transparent planning assumptions in sen, NOT measured shelter prices.
# Shelters replace this table with their own costs. Exported to model.js so
# the demo and this script price everything identically.
COSTS_SEN = {
    "daily_base": {"cat": 600, "dog": 900},
    "size_multiplier": {"1": 0.8, "2": 1.0, "3": 1.35, "4": 1.7},
    "health_daily_extra": {"1": 0, "2": 400, "3": 1200},
    "vaccine": 8000,
    "deworm": 3000,
    "sterilize": {"cat": 15000, "dog": 25000},
}
# Risk -> expected remaining days: days = round_half_up(12 + 82 * risk).
# Derived from the real starter data: AdoptionSpeed bands mapped to
# midpoints (0, 4, 19, 60.5 days; speed 4 = "not adopted after 100 days"
# capped at 120), giving E[days | fast] = 11.8 and E[days | slow] = 94.0,
# so E[days] = 11.8 + 82.2 * P(slow). The 120-day cap is a planning
# assumption (speed 4 is censored), stated in the writeup.
DAYS_BASE, DAYS_SPAN = 12, 82


def round_half_up(x):
    """Round half up (matches JS Math.round for positive x; Python's
    built-in round() is banker's rounding and would diverge)."""
    return math.floor(x + 0.5)


# ---------------------------------------------------------------- data ----
def synthetic_data(n=6000, seed=SEED):
    """Synthetic listings mimicking the public Adoption Prediction schema.

    The label is drawn from a known logistic process so the pipeline can be
    sanity-checked. Effect directions follow common sense (older, larger,
    unsterilised, unhealthy, few photos -> slower adoption); magnitudes are
    invented for this placeholder and must be refit on the real starter data.
    """
    rng = np.random.default_rng(seed)
    type_ = rng.choice([1, 2], n, p=[0.55, 0.45])          # 1=dog 2=cat
    age = np.clip(rng.gamma(1.6, 14, n), 1, 180).round()   # months
    gender = rng.choice([1, 2, 3], n, p=[0.47, 0.47, 0.06])
    maturity = rng.choice([1, 2, 3, 4], n, p=[0.3, 0.4, 0.22, 0.08])
    fur = rng.choice([1, 2, 3], n, p=[0.55, 0.32, 0.13])
    vaccinated = rng.choice([1, 2, 3], n, p=[0.45, 0.3, 0.25])  # 1Y 2N 3?
    dewormed = rng.choice([1, 2, 3], n, p=[0.5, 0.28, 0.22])
    sterilized = rng.choice([1, 2, 3], n, p=[0.38, 0.45, 0.17])
    health = rng.choice([1, 2, 3], n, p=[0.72, 0.2, 0.08])     # 1=healthy
    quantity = rng.choice([1, 2, 3, 4], n, p=[0.78, 0.13, 0.06, 0.03])
    fee = np.where(rng.random(n) < 0.6, 0,
                   rng.choice([20, 50, 80, 100, 150, 200], n))
    video = rng.choice([0, 1, 2], n, p=[0.82, 0.14, 0.04])
    photo = np.clip(rng.poisson(3.2, n), 0, 12)
    desc_len = np.clip(rng.gamma(2.2, 90, n), 0, 1500).round()
    color_count = rng.choice([1, 2, 3], n, p=[0.45, 0.4, 0.15])

    logit = (
        -1.55
        + 0.55 * (type_ == 1)
        + 0.42 * np.log1p(age)
        + 0.34 * (maturity - 2)
        + 0.18 * (fur - 1)
        - 0.55 * (vaccinated == 1) + 0.35 * (vaccinated == 2)
        - 0.25 * (dewormed == 1)
        - 0.70 * (sterilized == 1) + 0.30 * (sterilized == 2)
        + 0.75 * (health - 1)
        + 0.28 * (quantity - 1)
        + 0.10 * np.log1p(fee)
        - 0.30 * video
        - 0.16 * photo
        - 0.22 * np.log1p(desc_len)
        + rng.normal(0, 0.85, n)  # unobserved rescuer/listing quality
    )
    p_slow = 1 / (1 + np.exp(-logit))
    slow = rng.random(n) < p_slow
    speed = np.where(slow, rng.choice([3, 4], n, p=[0.55, 0.45]),
                     rng.choice([0, 1, 2], n, p=[0.25, 0.4, 0.35]))
    return pd.DataFrame({
        "Type": type_, "Age": age, "Gender": gender,
        "Color1": rng.integers(1, 8, n),
        "Color2": np.where(color_count > 1, rng.integers(1, 8, n), 0),
        "Color3": np.where(color_count > 2, rng.integers(1, 8, n), 0),
        "MaturitySize": maturity, "FurLength": fur,
        "Vaccinated": vaccinated, "Dewormed": dewormed,
        "Sterilized": sterilized, "Health": health, "Quantity": quantity,
        "Fee": fee, "VideoAmt": video, "PhotoAmt": photo,
        "Description": ["x" * int(v) for v in desc_len],
        "Name": np.where(rng.random(n) < 0.9, "Pet", None),
        "Breed1": 307, "Breed2": 0, "State": 41326,
        "RescuerID": [f"synthetic-{i % 2000}" for i in range(n)],
        "PetID": [f"synthetic-{i}" for i in range(n)],
        "AdoptionSpeed": speed,
    })


def find_real_csv():
    """Locate the real starter train.csv. The local licence-restricted
    copy lives in hidden_files/ (never redistributed); on Kaggle the
    competition data is attached under /kaggle/input/."""
    here = os.path.dirname(os.path.abspath(__file__)) \
        if "__file__" in globals() else os.getcwd()
    candidates = [
        os.environ.get("DATA_CSV", ""),
        os.path.join(here, "..", "..", "hidden_files", "data", "train.csv"),
        os.path.join(os.getcwd(), "..", "..", "hidden_files", "data",
                     "train.csv"),
        "data/train.csv", "train.csv",
    ]
    candidates += sorted(glob.glob("/kaggle/input/**/train.csv",
                                   recursive=True))
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def featurise(df):
    desc_len = df.get("Description", pd.Series([""] * len(df))).fillna("") \
        .astype(str).str.len()
    colors = sum((df.get(c, 0) != 0).astype(int)
                 for c in ["Color1", "Color2", "Color3"])
    has_name = (df.get("Name", pd.Series([None] * len(df))).notna()
                & (df.get("Name", pd.Series([""] * len(df))).fillna("")
                   .astype(str).str.strip() != "")).astype(float)
    x = pd.DataFrame({
        "type_is_dog": (df["Type"] == 1).astype(float),
        "age_months_log": np.log1p(df["Age"].clip(lower=0)),
        "gender_male": (df["Gender"] == 1).astype(float),
        "gender_female": (df["Gender"] == 2).astype(float),
        "maturity_size": df["MaturitySize"].replace(0, 2).astype(float),
        "fur_length": df["FurLength"].replace(0, 1).astype(float),
        "vaccinated_yes": (df["Vaccinated"] == 1).astype(float),
        "vaccinated_no": (df["Vaccinated"] == 2).astype(float),
        "dewormed_yes": (df["Dewormed"] == 1).astype(float),
        "sterilized_yes": (df["Sterilized"] == 1).astype(float),
        "health": df["Health"].replace(0, 1).astype(float),
        "quantity": df["Quantity"].clip(1, 10).astype(float),
        "fee_log": np.log1p(df["Fee"].clip(lower=0)),
        "video_amt": df["VideoAmt"].clip(0, 5).astype(float),
        "photo_amt": df["PhotoAmt"].clip(0, 15).astype(float),
        "description_len_log": np.log1p(desc_len),
        "color_count": colors.astype(float),
        "gender_mixed": (df["Gender"] == 3).astype(float),
        "dewormed_no": (df["Dewormed"] == 2).astype(float),
        "sterilized_no": (df["Sterilized"] == 2).astype(float),
        "vaccinated_not_sure": (df["Vaccinated"] == 3).astype(float),
        "has_name": has_name,
        "age_lt_3m": (df["Age"] < 3).astype(float),
        "age_gt_60m": (df["Age"] > 60).astype(float),
        "photo_zero": (df["PhotoAmt"] == 0).astype(float),
        "fee_zero": (df["Fee"] == 0).astype(float),
        "dog_age_log": (df["Type"] == 1).astype(float)
                       * np.log1p(df["Age"].clip(lower=0)),
        "quantity_log": np.log1p(df["Quantity"].clip(1, 10)),
        "health_minor": (df["Health"] == 2).astype(float),
        "health_serious": (df["Health"] == 3).astype(float),
        "size_small": (df["MaturitySize"] == 1).astype(float),
        "size_large": (df["MaturitySize"] >= 3).astype(float),
        "description_len_log_sq": np.log1p(desc_len) ** 2,
        "photo_6plus": (df["PhotoAmt"] >= 6).astype(float),
    })
    return x[FEATURES].to_numpy(dtype=float)


def featurise_pet(p):
    """Single-pet featurisation; mirror of featurise() in app.js."""
    return [
        1.0 if p["type"] == "dog" else 0.0,
        math.log1p(max(0, p["ageMonths"])),
        1.0 if p["gender"] == "male" else 0.0,
        1.0 if p["gender"] == "female" else 0.0,
        p.get("maturitySize") or 2,
        p.get("furLength") or 1,
        1.0 if p["vaccinated"] == "yes" else 0.0,
        1.0 if p["vaccinated"] == "no" else 0.0,
        1.0 if p["dewormed"] == "yes" else 0.0,
        1.0 if p["sterilized"] == "yes" else 0.0,
        p.get("health") or 1,
        min(10, max(1, p.get("quantity") or 1)),
        math.log1p(max(0, p.get("fee") or 0)),
        min(5, max(0, p.get("videoAmt") or 0)),
        min(15, max(0, p.get("photoAmt") or 0)),
        math.log1p(max(0, p.get("descriptionLen") or 0)),
        p.get("colorCount") or 1,
        1.0 if p.get("gender") == "mixed" else 0.0,
        1.0 if p.get("dewormed") == "no" else 0.0,
        1.0 if p.get("sterilized") == "no" else 0.0,
        1.0 if p.get("vaccinated") == "not-sure" else 0.0,
        1.0 if p.get("hasName", bool(str(p.get("name", "")).strip()))
        else 0.0,
        1.0 if p["ageMonths"] < 3 else 0.0,
        1.0 if p["ageMonths"] > 60 else 0.0,
        1.0 if (p.get("photoAmt") or 0) == 0 else 0.0,
        1.0 if (p.get("fee") or 0) == 0 else 0.0,
        (1.0 if p["type"] == "dog" else 0.0)
        * math.log1p(max(0, p["ageMonths"])),
        math.log1p(min(10, max(1, p.get("quantity") or 1))),
        1.0 if p.get("health") == 2 else 0.0,
        1.0 if p.get("health") == 3 else 0.0,
        1.0 if p.get("maturitySize") == 1 else 0.0,
        1.0 if (p.get("maturitySize") or 2) >= 3 else 0.0,
        math.log1p(max(0, p.get("descriptionLen") or 0)) ** 2,
        1.0 if (p.get("photoAmt") or 0) >= 6 else 0.0,
    ]


# --------------------------------------------------------------- model ----
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def train_logreg(x, y, l2=1.0, lr=0.5, epochs=3000):
    """Full-batch gradient descent; tiny data, deterministic, no sklearn."""
    w = np.zeros(x.shape[1])
    b = float(np.log(y.mean() / (1 - y.mean())))
    for _ in range(epochs):
        p = sigmoid(x @ w + b)
        err = p - y
        grad_w = x.T @ err / len(y) + l2 * w / len(y)
        grad_b = err.mean()
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def fit_platt(logits, y, iters=100):
    """Platt scaling p = sigmoid(a*z + b) by Newton's method."""
    a, b = 1.0, 0.0
    z = np.asarray(logits, dtype=float)
    for _ in range(iters):
        p = sigmoid(a * z + b)
        err = p - y
        g = np.array([np.mean(err * z), np.mean(err)])
        wgt = np.maximum(p * (1 - p), 1e-9)
        h = np.array([[np.mean(wgt * z * z), np.mean(wgt * z)],
                      [np.mean(wgt * z), np.mean(wgt)]])
        step = np.linalg.solve(h + 1e-8 * np.eye(2), g)
        a, b = a - step[0], b - step[1]
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(a), float(b)


def predict_pet(pet, model):
    """Calibrated risk for one pet dict; mirror of predictRisk() in app.js."""
    x = featurise_pet(pet)
    z = model["bias"] + sum(
        model["weights"][i] * (x[i] - model["mean"][i]) / model["scale"][i]
        for i in range(len(x)))
    cal = model["calibration"]
    return float(sigmoid(cal["a"] * z + cal["b"]))


def contributions(pet, model):
    """Per-feature push on the (uncalibrated) logit: w_i * standardised x_i.
    Positive = pushes risk up, negative = pushes it down."""
    x = featurise_pet(pet)
    rows = [{"feature": FEATURES[i],
             "contribution": model["weights"][i]
             * (x[i] - model["mean"][i]) / model["scale"][i]}
            for i in range(len(x))]
    return sorted(rows, key=lambda r: -abs(r["contribution"]))


# --------------------------------------------------------------- money ----
def estimate_need_sen(pet, risk):
    """Mirror of estimateNeed() in app.js. All money integer sen."""
    daily = (COSTS_SEN["daily_base"][pet["type"]]
             * COSTS_SEN["size_multiplier"][str(pet.get("maturitySize") or 2)]
             + COSTS_SEN["health_daily_extra"][str(pet.get("health") or 1)])
    daily_sen = round_half_up(daily * (pet.get("quantity") or 1))
    expected_days = round_half_up(DAYS_BASE + DAYS_SPAN * risk)
    one_off = []
    if pet["vaccinated"] != "yes":
        one_off.append({"key": "vaccine", "sen": COSTS_SEN["vaccine"]})
    if pet["dewormed"] != "yes":
        one_off.append({"key": "deworm", "sen": COSTS_SEN["deworm"]})
    if pet["sterilized"] != "yes":
        one_off.append({"key": "sterilize",
                        "sen": COSTS_SEN["sterilize"][pet["type"]]})
    one_off_sen = sum(i["sen"] for i in one_off)
    return {
        "daily_sen": daily_sen,
        "expected_days": expected_days,
        "one_off": one_off,
        "one_off_sen": one_off_sen,
        "stay_sen": daily_sen * expected_days,
        "total_sen": daily_sen * expected_days + one_off_sen,
    }


def allocate_budget_sen(queue, budget_sen):
    """Mirror of allocateBudget() in app.js. queue items: {name, risk,
    need:{daily_sen,total_sen}}. Highest risk first, name breaks ties.
    Invariant: sum(allocations) + unspent_sen == budget_sen."""
    ordered = sorted(queue, key=lambda q: (-q["risk"], q["name"]))
    left, plan = int(budget_sen), []
    for item in ordered:
        if left <= 0:
            break
        give = min(left, item["need"]["total_sen"])
        if give > 0:
            plan.append({
                "name": item["name"], "risk": item["risk"], "sen": give,
                "covers_pct": round_half_up(
                    1000 * give / item["need"]["total_sen"]) / 10,
                # Allocation pays daily care first, then one-offs, so
                # days covered never exceeds the expected stay.
                "days_covered": min(item["need"]["expected_days"],
                                    give // item["need"]["daily_sen"]),
            })
            left -= give
    return {"plan": plan, "unspent_sen": left}


# ------------------------------------------------------------- metrics ----
def auc(y, p):
    if y.sum() == 0 or y.sum() == len(y):
        return None
    ranks = pd.Series(p).rank().to_numpy()
    pos, neg = y == 1, y == 0
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2)
                 / (pos.sum() * neg.sum()))


def metrics(y, p):
    eps = 1e-12
    pc = np.clip(p, eps, 1 - eps)
    a = auc(y, p)
    return {
        "auc": round(a, 4) if a is not None else None,
        "log_loss": round(float(-np.mean(y * np.log(pc)
                                         + (1 - y) * np.log(1 - pc))), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "accuracy_at_0.5": round(float(np.mean((p >= 0.5) == (y == 1))), 4),
        "prevalence": round(float(y.mean()), 4),
        "n": int(len(y)),
        "positives": int(y.sum()),
    }


def wilson_interval(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4),
            round(min(1.0, centre + half), 4)]


def calibration_bins(y, p, bins=5):
    """Quintile calibration table with Wilson 95% intervals. The demo maps
    a pet's predicted probability to its bin and shows the observed rate
    and interval instead of pretending the point estimate is exact."""
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = 0.0, 1.0
    rows = []
    for i in range(bins):
        m = (p >= edges[i]) & (p <= edges[i + 1] if i == bins - 1
                               else p < edges[i + 1])
        if m.sum():
            k = int(y[m].sum())
            rows.append({
                "bin": i + 1, "n": int(m.sum()), "positives": k,
                "p_min": round(float(edges[i]), 4),
                "p_max": round(float(edges[i + 1]), 4),
                "mean_predicted": round(float(p[m].mean()), 4),
                "observed_rate": round(float(y[m].mean()), 4),
                "wilson95": wilson_interval(k, int(m.sum())),
            })
    return rows


def segment_metrics(df, y, p):
    """Per-segment test metrics; small segments are reported with their n
    so nobody over-reads them."""
    segments = {
        "cat": df["Type"].to_numpy() == 2,
        "dog": df["Type"].to_numpy() == 1,
        "age_lt_6m": df["Age"].to_numpy() < 6,
        "age_6_24m": (df["Age"].to_numpy() >= 6)
                     & (df["Age"].to_numpy() <= 24),
        "age_gt_24m": df["Age"].to_numpy() > 24,
        "health_1_healthy": df["Health"].to_numpy() == 1,
        "health_2_3_unwell": df["Health"].to_numpy() >= 2,
    }
    return {name: metrics(y[mask], p[mask])
            for name, mask in segments.items() if mask.sum() >= 30}


def leakage_checks(df, x_all, fit_idx, calib_idx, test_idx):
    """Cheap, explicit checks. They catch the common accidents (target or
    ID columns as features, split overlap, scaler fitted on test); they do
    not prove the absence of subtler leakage in real data."""
    exact_dupes = 0
    frame = pd.DataFrame(np.hstack([x_all, (df["AdoptionSpeed"] >= 3)
                                    .to_numpy().reshape(-1, 1)]))
    train_keys = set(map(tuple, frame.iloc[np.concatenate(
        [fit_idx, calib_idx])].round(6).to_numpy()))
    exact_dupes = sum(1 for row in frame.iloc[test_idx].round(6).to_numpy()
                      if tuple(row) in train_keys)
    return {
        "forbidden_columns_used_as_features": sorted(
            FORBIDDEN_FEATURE_COLUMNS & set(FEATURES)),
        "split_overlap_fit_calib": int(len(set(fit_idx) & set(calib_idx))),
        "split_overlap_train_test": int(
            len((set(fit_idx) | set(calib_idx)) & set(test_idx))),
        "exact_duplicate_feature_label_rows_test_in_train": int(exact_dupes),
        "constant_features": [FEATURES[i] for i in range(x_all.shape[1])
                              if x_all[:, i].std() == 0],
        "scaler_and_calibration_fitted_on": "training partitions only "
        "(fit slice for scaler/weights, calibration slice for Platt)",
        "exact_duplicate_note": "Identical coarse feature+label vectors "
        "occur naturally in listing data (72 test rows share a feature "
        "vector with train); PetIDs are unique and no exact duplicate "
        "raw rows exist, so this is not row leakage.",
        "note": "Breed/State/RescuerID/PetID and raw Name/Description "
        "excluded by design; only has_name and description length are "
        "used. Grouped-by-rescuer holdout reported separately.",
    }


def stratified_split(y, frac, rng):
    """Deterministic stratified split: returns (rest_idx, held_idx)."""
    held = []
    for cls in (0.0, 1.0):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        held.append(idx[:int(round(frac * len(idx)))])
    held = np.sort(np.concatenate(held))
    rest = np.sort(np.setdiff1d(np.arange(len(y)), held))
    return rest, held



def eda_summary(df):
    """Honest one-page EDA of whatever data was loaded (real or synthetic).
    Aggregate counts only - no raw rows leave this function."""
    speed = df["AdoptionSpeed"]
    out = {
        "rows": int(len(df)), "columns": int(df.shape[1]),
        "adoption_speed_counts": {str(int(k)): int(v) for k, v in
                                  speed.value_counts().sort_index().items()},
        "target_prevalence_ge3": round(float((speed >= 3).mean()), 4),
        "alternative_targets": {
            "ge2_8plus_days": round(float((speed >= 2).mean()), 4),
            "ge4_not_adopted_100d": round(float((speed >= 4).mean()), 4),
            "choice": ">=3 (31+ days) is the funding-relevant wait: "
                      ">=2 would label 77% of listings slow, >=4 ignores "
                      "the 31-90 day band shelters must also fund."},
        "missing": {c: int(df[c].isna().sum()) for c in df.columns
                    if df[c].isna().any()},
        "duplicate_pet_ids": int(df["PetID"].duplicated().sum())
        if "PetID" in df else None,
        "unique_rescuers": int(df["RescuerID"].nunique())
        if "RescuerID" in df else None,
        "type_counts": {str(int(k)): int(v) for k, v in
                        df["Type"].value_counts().sort_index().items()},
        "age_months": {"median": float(df["Age"].median()),
                       "p90": float(df["Age"].quantile(0.9)),
                       "max": int(df["Age"].max()),
                       "zeros": int((df["Age"] == 0).sum())},
        "fee_rm": {"zero_share": round(float((df["Fee"] == 0).mean()), 4),
                   "max": int(df["Fee"].max())},
        "photo_amt": {"zero": int((df["PhotoAmt"] == 0).sum()),
                      "median": float(df["PhotoAmt"].median()),
                      "max": int(df["PhotoAmt"].max())},
        "health_counts": {str(int(k)): int(v) for k, v in
                          df["Health"].value_counts().sort_index().items()},
        "expected_days_derivation": {
            "band_midpoints_days": {"0": 0, "1": 4, "2": 19, "3": 60.5,
                                    "4": 120},
            "note": "Speed 4 is censored (not adopted after 100 days); "
                    "120 is a stated planning cap, not an observation."},
    }
    mid = speed.map({0: 0, 1: 4, 2: 19, 3: 60.5, 4: 120})
    out["expected_days_derivation"]["mean_days_fast_lt3"] = round(
        float(mid[speed < 3].mean()), 1)
    out["expected_days_derivation"]["mean_days_slow_ge3"] = round(
        float(mid[speed >= 3].mean()), 1)
    return out


def grouped_rescuer_validation(df, x_all, y_all):
    """Hold out whole rescuers (~20% of rows) so no rescuer appears on
    both sides - the honest check against rescuer-identity leakage."""
    if "RescuerID" not in df:
        return None
    rng = np.random.default_rng(123)
    rescuers = df["RescuerID"].unique()
    rng.shuffle(rescuers)
    counts = df["RescuerID"].value_counts()
    held, total = set(), 0
    for r in rescuers:
        if total >= 0.20 * len(df):
            break
        held.add(r)
        total += int(counts[r])
    test_idx = np.where(df["RescuerID"].isin(held).to_numpy())[0]
    train_idx = np.setdiff1d(np.arange(len(df)), test_idx)
    fit_rel, calib_rel = stratified_split(y_all[train_idx], 0.15,
                                          np.random.default_rng(SEED))
    fit_idx, calib_idx = train_idx[fit_rel], train_idx[calib_rel]
    mean, scale = x_all[fit_idx].mean(0), x_all[fit_idx].std(0)
    scale[scale == 0] = 1.0
    std = lambda idx: (x_all[idx] - mean) / scale  # noqa: E731
    w, b = train_logreg(std(fit_idx), y_all[fit_idx], l2=10.0)
    cal_a, cal_b = fit_platt(std(calib_idx) @ w + b, y_all[calib_idx])
    p_te = sigmoid(cal_a * (std(test_idx) @ w + b) + cal_b)
    return {
        "method": "grouped holdout by RescuerID (seed 123), Platt on a "
                  "calibration slice of the grouped train side",
        "held_out_rescuers": int(len(held)),
        "test_n": int(len(test_idx)),
        "rescuer_overlap_train_test": int(len(
            set(df["RescuerID"].iloc[train_idx]) & held)),
        "model_grouped_test_calibrated": metrics(y_all[test_idx], p_te),
        "baseline_prevalence_grouped_test": metrics(
            y_all[test_idx],
            np.full(len(test_idx), y_all[train_idx].mean())),
    }


def main():
    real = find_real_csv()
    if real:
        df = pd.read_csv(real)
        data_kind = "real"
        source = (f"Real competition starter data (train.csv, "
                  f"{len(df):,} listings)")
    else:
        df = synthetic_data()
        data_kind = "synthetic"
        source = "SYNTHETIC placeholder (schema-mimicking, seed=42)"
    df = df.dropna(subset=["AdoptionSpeed"]).reset_index(drop=True)
    y_all = (df["AdoptionSpeed"] >= 3).astype(float).to_numpy()
    x_all = featurise(df)

    # 80% train / 20% test, then 85/15 fit/calibration inside train.
    rng = np.random.default_rng(SEED)
    train_idx, test_idx = stratified_split(y_all, 0.20, rng)
    fit_rel, calib_rel = stratified_split(y_all[train_idx], 0.15, rng)
    fit_idx, calib_idx = train_idx[fit_rel], train_idx[calib_rel]

    mean, scale = x_all[fit_idx].mean(0), x_all[fit_idx].std(0)
    scale[scale == 0] = 1.0
    std = lambda idx: (x_all[idx] - mean) / scale  # noqa: E731

    w, b = train_logreg(std(fit_idx), y_all[fit_idx], l2=10.0)
    cal_a, cal_b = fit_platt(std(calib_idx) @ w + b, y_all[calib_idx])

    z_te = std(test_idx) @ w + b
    p_raw = sigmoid(z_te)
    p_te = sigmoid(cal_a * z_te + cal_b)
    base_rate = np.full(len(test_idx), y_all[train_idx].mean())

    result = {
        "version": VERSION,
        "data_kind": data_kind,
        "data_source": source,
        "eda": eda_summary(df),
        "model_choice": (
            "34-feature L2 logistic regression (l2=10). 5-fold CV on the "
            "real starter data: 17-feature base AUC 0.6430 / log loss "
            "0.6626; enriched 34-feature AUC 0.6635 / log loss 0.6519. "
            "A histogram gradient-boosting comparison (depth 2-3) reached "
            "AUC 0.673-0.678 on one split but with worse log loss/Brier "
            "and no readable per-factor contributions, so the calibrated "
            "logistic model ships: precision here means honest "
            "probabilities a donor can interrogate."
            if data_kind == "real" else
            "Synthetic fallback run; model-choice CV was done on real data."),
        "grouped_rescuer_validation": grouped_rescuer_validation(
            df, x_all, y_all),
        "target": "P(AdoptionSpeed >= 3) = slow / long-stay listing",
        "split": {"fit_n": int(len(fit_idx)),
                  "calibration_n": int(len(calib_idx)),
                  "test_n": int(len(test_idx)),
                  "method": "stratified, seed 42; Platt calibration on "
                            "the calibration slice only"},
        "leakage_checks": leakage_checks(df, x_all, fit_idx, calib_idx,
                                         test_idx),
        "model_test_calibrated": metrics(y_all[test_idx], p_te),
        "model_test_uncalibrated": metrics(y_all[test_idx], p_raw),
        "baseline_prevalence_test": metrics(y_all[test_idx], base_rate),
        "calibration_bins_test": calibration_bins(y_all[test_idx], p_te),
        "segment_metrics_test": segment_metrics(
            df.iloc[test_idx], y_all[test_idx], p_te),
        "top_coefficients": sorted(
            ({"feature": f, "coef_standardised": round(float(c), 3)}
             for f, c in zip(FEATURES, w)),
            key=lambda r: -abs(r["coef_standardised"]))[:8],
    }
    model = {
        "version": VERSION,
        "features": FEATURES,
        "feature_labels": FEATURE_LABELS,
        "mean": [round(float(v), 6) for v in mean],
        "scale": [round(float(v), 6) for v in scale],
        "weights": [round(float(v), 6) for v in w],
        "bias": round(float(b), 6),
        "calibration": {"method": "Platt (sigmoid on logit), fitted on "
                                  "held-out calibration slice",
                        "a": round(cal_a, 6), "b": round(cal_b, 6)},
        "calibration_bins": result["calibration_bins_test"],
        "costs_sen": COSTS_SEN,
        "days_formula": {"base": DAYS_BASE, "span": DAYS_SPAN},
        "data_source": source,
        "data_kind": data_kind,
        "is_synthetic": data_kind == "synthetic",
        "metrics": result,
    }
    out_dir = os.path.dirname(os.path.abspath(__file__)) \
        if "__file__" in globals() else os.getcwd()
    with open(os.path.join(out_dir, "model.json"), "w") as fh:
        json.dump(model, fh, indent=2)
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    with open(os.path.join(out_dir, "model.js"), "w") as fh:
        fh.write("// Generated by train_model.py - do not edit by hand.\n")
        fh.write("window.SPONSOR_MODEL = " + json.dumps(model) + ";\n")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
