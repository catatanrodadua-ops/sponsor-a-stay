# Sponsor-a-Stay — PetFinder.my AI Fur Good

**Fund the Wait, Not Just the Wish.**

**Brief: detailed and precise, but still simple and easy to access.**
Long-stay risk model + costed sponsor packages + donor budget matching,
now wrapped in a bilingual fundraising-platform demo (home, explore,
pet profiles, simulated checkout, share-to-sponsor campaigns, shelter /
donor / admin dashboards, impact & transparency) around the original
3-step AI analysis flow: (1) enter the pet, (2) see risk and cost,
(3) pick a package / split a budget. **The platform layer is a
transparent simulation** — sample shelters/pets (SVG illustrations, no
competition photos), simulated donations recorded only on the visitor's
device, labelled on every view; no real money moves. Honesty rules in
the locked baseline: cost tables are stored per `shelterId` (one
shelter's edits never overwrite another's, even in the same currency;
switching currency loads that country's illustrative assumption table
for that shelter only, never a symbol swap), sample shelters are
labelled "simulated verification", and default cost tables are
labelled "illustrative planning estimates" until a shelter enters its
actual prices. Production design:
`ARCHITECTURE.md`. Built for the Kaggle hackathon
*PetFinder.my — AI Fur Good* (entry/team-merger deadline 21 Feb 2027;
final submission 28 Feb 2027 23:59 UTC = 1 Mar 2027 07:59 WITA;
US$50,000 total prizes). James's Kaggle account `catatanrodadua` is
verified joined; nothing has been submitted on Kaggle yet. Public repo:
https://github.com/catatanrodadua-ops/sponsor-a-stay
Live demo (GitHub Pages, free tier): https://catatanrodadua-ops.github.io/sponsor-a-stay/

## What v4 changed (stronger model, grouped-CV ablation)

- Ensemble: 0.4 × L2 logistic regression + 0.6 × LightGBM (500
  shallow 7-leaf trees exported as compact JSON, ~68 KB) over **60
  form-replicable features**. New: coarse breed group dropdown
  (mixed/local, domestic cat, named-breed cross, named breed, not
  sure), Malaysian-state dropdown, and interactions from existing
  fields. Both new fields are optional; "not sure" maps to
  population-average fractions, not a silent guess.
- Grouped-by-rescuer 5-fold CV (pooled OOF, n=14,993): v3
  34-feature logistic AUC 0.6605 → +coarse breed 0.6750 → logistic
  60 features 0.6793 → LightGBM 0.6863 → **shipped blend AUC
  0.6872, log loss 0.6372, Brier 0.2232**. Held-out test (n=2,998):
  **AUC 0.7042, log loss 0.6252, Brier 0.2180, accuracy 65.3%**.
- Exact-breed/state target encoding, description-text features and
  TF-IDF tested and rejected (no grouped-CV gain over coarse
  groups). Post-hoc Platt/isotonic calibration worsened grouped-CV
  calibration, so none is applied; OOF calibration quintiles track
  observed rates within ~1 point.
- Demo is one self-contained ~250 KB HTML file, still offline,
  zero external scripts. Python/JS prediction parity pinned in
  `test_demo.js`.

## What v3 changed (real starter data refit)

- Model refit on the **real competition starter data** (`train.csv`,
  14,993 listings; licence-restricted raw files stay in
  `hidden_files/`, never in this package or a public repo).

## What v2 changed

**Simple**
- One screen, three numbered steps, one main action per step. Optional
  fields fold into "More details"; technical detail folds into
  "How it works" / "Cara kerjanya".
- Plain language in English and Bahasa Indonesia (toggle; default follows
  the browser language). Sample pets are labelled "sample/contoh".

**Detailed & precise**
- Probabilities are shown with an honest range: the
  calibration bin, its observed rate, and its Wilson 95% interval — not a
  falsely precise single number. The lead calls the output a rough
  estimate, and an honest-limit line next to the risk result states the
  test AUC (0.70 vs 0.50 chance, ~65% accuracy). Cost totals also show a
  low–high range (interval widened to include the point estimate), and
  the total row itself is labelled a planning assumption.
- Top factors pushing this pet's risk up/down, from model coefficients.
- Full cost breakdown per component with explicit assumptions (planning
  figures a shelter can replace, not measured prices), anchored in
  "How it works" to verified Malaysian figures: SPCA Selangor adoption
  packages (RM 280/RM 350, official site), Oyen 2026 private-vet
  ranges, and basic commercial boarding (~RM 28/RM 35 a night) — see
  `DATA_SOURCES.md`. The demo daily base (RM 6 cat / RM 9 dog) sits
  well below commercial boarding.
- Money is integer sen end to end. Daily cost rounded half-up once;
  packages are exact multiples; budget allocation (highest risk first,
  daily care paid before one-offs) always satisfies
  allocated + unspent = budget, to the sen — verified at RM 0, RM 5,
  RM 123.45, RM 150 and RM 100,000. Queue items carry unique ids, so
  same-named and unnamed pets allocate independently (`test_demo.js`).
  The queue and budget persist across reloads via `localStorage`
  (best-effort, try/catch for `file://`); a Clear queue button empties
  it, and a cleared queue stays cleared.
- Specific validation errors per field (required / whole number / range /
  money format), in both languages, with focus moved to the first error.
- Training: grouped-by-rescuer 5-fold CV ablation for model
  selection, stratified held-out test split, explicit leakage checks
  (no target/ID features, zero split overlap, no exact duplicate
  rows), prevalence baseline, calibration table, and per-segment
  metrics (cat/dog, age bands, health).

**Easy to access**
- Static demo, one self-contained `index.html` (~173 KB, model + app
  inlined), works offline from `file://`, no server, no
  paid API, system fonts, no external requests. Dark mode follows
  `prefers-color-scheme`; the full "How it works" section is bilingual.
- Accessibility checklist below.

## Files

| File | What it is |
|---|---|
| `index.html` | The demo: one self-contained file (EN/ID), model and app inlined — safe to copy/share on its own. Platform views (hash routing) + the original 3-step analysis; judges can enter a new pet and get risk + honest interval, factors, costed need, packages, and exact budget allocation. |
| `ARCHITECTURE.md` | Production architecture: backend/DB schema, roles, shelter verification, real payment flow via provider webhooks, server anti-abuse, honest production costs (RM 0 is demo-only). |
| `app.js` + `model.js` | Readable demo sources. `app.js` is edited by hand; `model.js` is generated by `train_model.py`. After changing either, run `build_demo.py` to re-inline them into `index.html`. |
| `build_demo.py` | Regenerates the inlined script blocks in `index.html` from `model.js` + `app.js` (marker comments in the HTML). |
| `test_demo.js` | Node tests (`node test_demo.js`): allocation + budget invariant in all ranking modes, AI Rescue Priority, multi-currency money, sample-pet targets, share-link parsing, anti-abuse caps/rate limits, storage migration v1→v2, EN/ID parity (274 keys). |
| `train_model.py` | Trains the logistic+LightGBM ensemble (60 features; needs scikit-learn + lightgbm, both standard on Kaggle); grouped-CV ablation, EDA, leakage checks, segment metrics |
| `sponsor_a_stay.ipynb` | Kaggle notebook: same training code, runs end-to-end, exports demo parameters. |
| `model.json` / `model.js` / `metrics.json` | Generated by `train_model.py` — do not edit by hand. |
| `WRITEUP.md` | Draft Kaggle Writeup (English, 1,315 words incl. draft notes; limit 1,500), real-data metrics with [bracketed] items to fill. |
| `DATA_SOURCES.md` | Research notes on the starter dataset/schema. |
| `VIDEO_SCRIPT.md` | Demo video script (≤3 min) with shot list. |
| `cover.png` / `make_cover.py` | Writeup cover image (1200×630) and its generator script. |
| `LICENSE` / `.gitignore` | MIT licence; raw competition data (`data/`, `*.csv`) is never committed. |

## Run it

```bash
python3 train_model.py   # real starter data if found (see search paths
                         # in find_real_csv), else labelled synthetic
# On Kaggle the notebook finds /kaggle/input/**/train.csv automatically.

python3 build_demo.py    # re-inline model.js + app.js into index.html
                         # (run after editing app.js or retraining)
xdg-open index.html      # demo, no server needed, single file
node --check app.js && node --check model.js
```

Requirements: Python 3 with `numpy`, `pandas`, `scikit-learn` and `lightgbm` (all preinstalled on Kaggle).

## Verified v4 results (real starter data)

EDA: 14,993 listings × 24 columns; AdoptionSpeed 0/1/2/3/4 =
410/3,090/4,037/3,259/4,197, so target P(speed ≥ 3) prevalence is
**49.7%** (≥2 would be 76.7%, ≥4 is 28.0%). Missing only Name (1,265)
and Description (13); no duplicate PetIDs or exact duplicate rows;
5,595 rescuers (top 10 hold 12.7% of listings); median age 3 months
(max 255, 179 newborns); 84.5% fee = RM 0 (max RM 3,000); 341 listings
with no photo (median 3, max 30); health mostly healthy (14,478 /
481 minor / 34 serious).

Grouped-by-rescuer 5-fold CV ablation (pooled OOF, n=14,993):
34-feature logistic AUC 0.6605 / log loss 0.6534 → +coarse breed
0.6750 / 0.6450 → logistic 60 features 0.6793 / 0.6429 → LightGBM
0.6863 / 0.6378 → shipped blend **0.6872 / 0.6372, Brier 0.2232,
accuracy 63.9%** (fold AUCs 0.663–0.710). OOF calibration quintiles:
predicted 28.5/39.1/48.2/58.8/74.1% vs observed
28.8/38.9/47.6/58.3/75.1%.

Stratified split fit 10,196 / calibration 1,799 / test 2,998.
Shipped blend, held-out test: **AUC 0.7042, log loss 0.6252, Brier
0.2180, accuracy@0.5 0.6531** vs prevalence baseline AUC 0.500, log
loss 0.6931, Brier 0.2500. Test calibration quintiles: predicted
29.0/39.7/48.7/59.2/74.6% vs observed 29.0/35.1/47.7/59.4/77.5%.
Segment AUCs: cat 0.699 (n=1,337), dog 0.706 (n=1,661), age <6m
0.656 (n=1,905), 6–24m 0.719 (n=805), >24m 0.736 (n=288), healthy
0.705 (n=2,896), unwell 0.681 (n=102). Leakage checks clean (68
test rows share an identical coarse feature+label vector with
train, expected in listing data; PetIDs unique). Python vs JS
outputs
identical (risk diff <1e-9, sen amounts and allocations exact) for 4
pets including newborn/age-0/fee-0/photo-0/unnamed and senior edge
cases; budget invariant verified at RM 0 / 5 / 123.45 / 150 / 100,000.
Notebook executed end-to-end locally on the real data with the same
metrics. Historical listings are not live shelter data; associations
are not causal effects.

## Accessibility checklist (what was actually tested)

Tested automatically / structurally in this build:
- [x] Every input/select/textarea has a connected `<label for>`; no
      duplicate IDs; no positive `tabindex` (tab order = reading order).
- [x] Contrast ratios computed for all text/background pairs: body
      14.95:1, muted 7.82:1 (7.23–8.23:1 on card), primary button 5.72:1,
      hover/pressed 8.30:1, error 8.30:1, badge 12.76:1, panel 15.75:1,
      panel accent 10.48:1, panel hint 11.39:1 — all pass WCAG AA (≥4.5:1).
      Dark mode (`prefers-color-scheme`) recomputed the same way: body
      15.30:1, muted 10.59:1, card text 13.69:1, accent text 9.24:1,
      error 9.54:1, warning panel 10.65:1, worst pair still the primary
      button at 5.72:1 — all pass AA.
- [x] Touch targets: inputs/selects/buttons/summary ≥44 px min-height
      (primary actions 48 px); package rows are 48 px labels (the radio
      circle itself is 24 px, its label row is the target).
- [x] Risk is never colour-only: text band + symbol (●/◐/▲) + striped
      meter with `role="meter"` and aria values.
- [x] `aria-live` on result, package choice, and queue; `aria-invalid` +
      specific error text + focus to first error; skip link; semantic
      header/main/section/footer/fieldset/legend/table captions;
      `:focus-visible` outline; `prefers-reduced-motion` respected;
      responsive single-column layout under 640 px (usable at 360 px);
      language toggle with `aria-pressed` and `<html lang>` updated.
- [x] No external requests; works offline; user-entered names are
      HTML-escaped.

Not tested automatically (needs a human / real devices before submit):
- [ ] Screen-reader pass (NVDA/VoiceOver/TalkBack) and full keyboard-only
      walkthrough in a real browser.
- [ ] 200% zoom / text-spacing reflow, forced-colours mode, and real
      360 px Android device check.
- [ ] Bahasa Indonesia copy review by a native speaker for tone.

## Cost estimate per 1,000 users

- Inference: client-side arithmetic → **RM 0** marginal, no API keys.
- Hosting: one ~250 KB static file on GitHub Pages free tier = RM 0 (demo only — production costs in `ARCHITECTURE.md`);
  budgeting
  ~RM 25/month (small paid tier + domain) at 1,000 monthly users is
  **≈ RM 25 per 1,000 users per month**, RM 0 on a free tier. Recompute
  with the final host before submitting.
- Funds side (illustrative): one RM 50/month sponsor covers roughly
  3–10 days of care for a typical pet in the demo cost table.

## Still missing before this can be submitted

1. **Final demo video** (`demo-video-final.mp4`, platform cut) upload
   to YouTube, replacing the initial cut
   https://youtu.be/bWPG2kh_qOo in the writeup; screenshots in
   `screenshots/final/` (cover image done).
2. Create the Kaggle writeup from `WRITEUP.md` (≤ 1,500 words, all
   links filled) and submit after final approval.
3. Human accessibility pass (above) and, ideally, one real
   shelter/rescuer to sanity-check costs and package framing
   (initial published-price research done 2026-12-18, see
   `DATA_SOURCES.md`; a real shelter's own figures are still ideal).
