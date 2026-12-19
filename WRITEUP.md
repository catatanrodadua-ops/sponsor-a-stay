# Sponsor-a-Stay: fund the wait, not just the wish


## The problem

Shelters do not only need adopters; they need to survive the wait. In the
competition starter data (14,993 historical listings), half of all pets
(49.7%) were still waiting after about a month, and 28.0% had not been
adopted after 100 days. Every waiting day costs food, care, and a kennel.
A generic "Donate Now" button does not tell a donor whose wait is
longest, what it costs, or what a small monthly amount actually buys.

Our design brief was: **detailed and precise, but still simple and easy
to access.** Precision means honest numbers — calibrated probabilities
with uncertainty intervals, money that adds up to the sen — not extra
decimal places. Simple means a donor or judge finishes in three steps.

## What we built

Sponsor-a-Stay is a static web app (~250 KB, works offline, no server, no
paid API) with a real model under the hood, in English and Bahasa
Indonesia. Around the analysis core sits a fundraising-platform demo —
home, explore, pet profiles with itemised targets and progress,
simulated checkout, share-to-sponsor campaign links, and shelter /
donor / admin dashboards. That layer is a **transparent simulation**:
sample shelters and pets (SVG illustrations, never competition
photos), donations simulated and recorded only on the visitor's
device, labelled on every view; no real money moves. Sample-pet risk
is computed live by the same model and targets come from shelter cost
tables in MYR/IDR/SGD/USD stored **per shelter** — one shelter's
edits never overwrite another's, even in the same currency — and
switching currency loads that country's illustrative assumption
table for that shelter only, never a symbol swap on old numbers.
Sample shelters are labelled "simulated verification" and default
tables "illustrative planning estimates", so nothing sample is
dressed up as verified or as actual prices. This build is the
locked baseline; model and features are unchanged since. Ranking defaults to risk-only —
simulation on the real data showed it near-optimal for reaching pets
that truly wait long (79–86% of funds vs ~50% random); an opt-in AI
Rescue Priority mode (80% risk + 10% urgency + 10% funding gap, all
components shown) trades a little targeting accuracy for fairness.
The core flow:

1. **Enter the pet.** Only the basics up front (type, age, size, health,
   photos, vaccination/deworming/sterilisation); optional details fold
   away. Invalid input gets a specific, plain-language error next to the
   field, not a silent failure.
2. **See risk and cost.** An ensemble of logistic regression (40%)
   and LightGBM gradient boosting (60%, 500 shallow trees running in
   the browser) over 60 listing features estimates P(slow adoption),
   defined as AdoptionSpeed ≥ 3 (still waiting after roughly a month;
   ≥ 2 would label 77% of listings slow, ≥ 4 would ignore the
   31–90-day band shelters must also fund). Breed enters only as a
   coarse group a shelter can pick from a dropdown (mixed/local,
   domestic cat, named-breed cross, named breed, not sure) and state
   as a Malaysian-state dropdown; both are optional, and "not sure"
   maps to population-average values rather than a silent guess. The
   page shows the estimate *with its honest range*: the calibration
   bin it falls in, that bin's observed rate, and its Wilson 95%
   interval. It also names the top factors pushing this pet's risk up
   and down, from the logistic component's coefficients —
   associations, not causal effects. Risk maps to expected days using
   the starter data itself (fast listings averaged ≈12 days, slow
   ones ≈94, with speed 4 capped at a stated 120 days because it is
   censored), and a transparent, shelter-editable cost table turns
   that into a ringgit figure with line items and a low–high total
   range. Sponsor packages (7 or 30 days of care, vaccination,
   sterilisation, full expected stay) are one tap each.
3. **Split a budget.** A monthly budget is allocated across a campaign
   queue, highest-risk first. All money is integer sen; daily cost is
   rounded half-up once, packages are exact multiples, and
   allocated + unspent always equals the budget to the sen — including
   a RM 5 budget, which is allocated in full as partial funding.

Accessibility is part of the product: semantic HTML, labelled fields,
visible keyboard focus, WCAG AA contrast (measured 5.7:1–15.8:1),
≥44 px touch targets, risk as text and symbol not colour alone, live
regions, reduced-motion support, 360 px phone to desktop. Python and
JavaScript arithmetic verified identical, including edge cases
(newborn, zero fee/photos, tiny budgets).

## Data and validation

The model is trained on the real competition starter data: `train.csv`,
14,993 listings, 24 columns (8,132 dogs, 6,861 cats; median age
3 months; 84% with no adoption fee; only 515 listings with any health
issue). Missing values are limited to Name (1,265) and Description (13);
there are no duplicate PetIDs and no exact duplicate rows. No
PetFinder.my website data was scraped or queried, and raw competition
data is not redistributed. Features are all replicable from the demo form: rescuer identity,
exact breed identity, and raw name/description text are excluded by
design (only "has a name", description length, a coarse breed group,
and state are used), so the model cannot memorise who listed the pet.

Model selection used grouped-by-rescuer 5-fold CV (whole rescuers
per fold, zero overlap, pooled out-of-fold metrics on all 14,993
listings). Ablation: previous 34-feature logistic AUC 0.661 /
log loss 0.653; +coarse breed group 0.675 / 0.645 (the single
biggest gain — mixed/local-breed dogs and domestic cats wait
longer); logistic on all 60 features 0.679 / 0.643; LightGBM 0.686 /
0.638; shipped 0.4/0.6 blend **AUC 0.687, log loss 0.637, Brier
0.223, accuracy 63.9%**. Exact-breed/state target encoding,
description-text features, and TF-IDF were tested and rejected: no
grouped-CV gain over the coarse dropdown groups. Post-hoc Platt and
isotonic calibration on a grouped calibration slice both worsened
grouped-CV log loss and calibration, so none is applied; blended
out-of-fold calibration quintiles track observed rates closely
(predicted 28.5/39.1/48.2/58.8/74.1% vs observed
28.8/38.9/47.6/58.3/75.1%). On a stratified held-out test split
(n=2,998, prevalence 49.7%) the blend reached **AUC 0.704, log loss
0.625, Brier 0.218** versus a prevalence baseline at AUC 0.500,
log loss 0.693, Brier 0.250. Per-segment test AUCs: cats 0.699
(n=1,337), dogs 0.706 (n=1,661), age <6 months 0.656 (n=1,905),
6–24 months 0.719 (n=805), >24 months 0.736 (n=288), healthy 0.705
(n=2,896), unwell 0.681 (n=102 — small, read with care). Largest
standardised logistic coefficients: mixed/local-breed dog +0.51,
older age +0.46, age 3–12 months +0.30, more photos −0.29 —
expected directions, reported as associations.

## Who pays, and how money reaches shelters

Donors pay for a package attached to a specific pet; the platform's job
is matching and accounting. In production (full design in
ARCHITECTURE.md) payments run through a licensed provider per country
(FPX/e-wallets, QRIS, cards/PayNow) with hosted checkout, so the
platform never touches card data; donations count only when a
signature-verified webhook confirms payment, in integer minor units,
capped at the remaining costed need. Shelters verify identity before
payouts, set their own cost table, and receive per-pet statements;
donors see what their amount covered. Anti-abuse: rate limits,
rapid-repeat flagging, share-source attribution kept strictly separate
from money (engagement is never funds), server-side re-scoring, and
audit logs. The demo implements the client-side layer of this and
labels it simulation throughout.

## Operating cost vs funds raised

Inference is 60 features, one dot product, and 500 shallow
tree traversals in the donor's browser — still no server. The demo on
GitHub Pages' free tier costs **RM 0 per 1,000 users**, and RM 0 is
claimed only for the demo. Production is not RM 0: roughly
RM 25–150/month for hosting, database and domain at small scale
(≈ RM 25–150 per 1,000 monthly users), plus provider fees of roughly
1–3% per donation, paid by donor top-up, a transparent platform fee,
or a CSR sponsor (ARCHITECTURE.md). One converted sponsor at RM 50/month
covers roughly 3–10 days of care for a typical pet in our cost table,
so a handful of sponsors per shelter per month pays for the system many
times over. The care-cost table is a stated planning assumption,
anchored well below basic commercial boarding in Malaysia (from
about RM 28/night cat, RM 35 dog; demo base RM 6/RM 9 a day), with
one-offs inside private-vet ranges and below SPCA Selangor's
RM 280/RM 350 adoption packages (sources in the demo's "How it
works" and DATA_SOURCES.md). We claim no fundraising lift until tested with a real
shelter; the expensive part of fundraising is trust and specificity,
which is what the packages provide.

## Limitations and next steps

- Starter listings are historical, not live shelter data; photo content,
  sentiment, and Pawpularity-style scores are not used yet, and the
  health segment is thin (515 listings). Description text contributes
  length only.
- Replace planning-assumption costs with a real shelter's own figures (published-price anchors are in place, a partner shelter check is not); the 120-day
  cap for speed-4 listings is a stated assumption, not an observation.
- A/B test package framing with a real shelter before claiming impact.

## Links

- Live demo: https://catatanrodadua-ops.github.io/sponsor-a-stay/
- Public notebook: https://www.kaggle.com/code/catatanrodadua/sponsor-a-stay-long-stay-model-ai-fur-good
- Code repository: https://github.com/catatanrodadua-ops/sponsor-a-stay
- Demo video (≤ 3 min): https://youtu.be/bWPG2kh_qOo
(initial cut; final cut replaces it once uploaded)
