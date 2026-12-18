# Sponsor-a-Stay: fund the wait, not just the wish

*Draft Kaggle Writeup for PetFinder.my — AI Fur Good. Replace every
[bracketed] item before submitting. Word limit: 1,500.*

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

Sponsor-a-Stay is a static web app (~83 KB, works offline, no server, no
paid API) with a real model under the hood, in English and Bahasa
Indonesia:

1. **Enter the pet.** Only the basics up front (type, age, size, health,
   photos, vaccination/deworming/sterilisation); optional details fold
   away. Invalid input gets a specific, plain-language error next to the
   field, not a silent failure.
2. **See risk and cost.** An L2-regularised logistic regression over 34
   listing features, Platt-calibrated on held-out data, estimates
   P(slow adoption), defined as AdoptionSpeed ≥ 3 (still waiting after
   roughly a month; ≥ 2 would label 77% of listings slow, ≥ 4 would
   ignore the 31–90-day band shelters must also fund). The page shows the
   estimate *with its honest range*: the calibration bin it falls in,
   that bin's observed rate, and its Wilson 95% interval. It also names
   the top factors pushing this pet's risk up and down, from the model
   coefficients — associations, not causal effects. Risk maps to
   expected days using the starter data itself (fast listings averaged
   ≈12 days, slow ones ≈94, with speed 4 capped at a stated 120 days
   because it is censored), and a transparent, shelter-editable cost
   table turns that into a ringgit figure with line items and a low–high
   total range. Sponsor packages (7 or 30 days of care, vaccination,
   sterilisation, full expected stay) are one tap each.
3. **Split a budget.** A monthly budget is allocated across a campaign
   queue, highest-risk first. All money is integer sen; daily cost is
   rounded half-up once, packages are exact multiples, and
   allocated + unspent always equals the budget to the sen — including
   a RM 5 budget, which is allocated in full as partial funding.

Accessibility is part of the product, not an afterthought: semantic
HTML, labelled fields, visible keyboard focus, logical tab order, WCAG
AA text contrast (measured 5.7:1–15.8:1), ≥44 px touch targets, risk
shown as text and symbol rather than colour alone, live regions for
results, reduced-motion support, and a layout that works from a 360 px
phone to a desktop. The same arithmetic runs in Python and JavaScript;
we verified identical risk, cost, and allocation outputs, including
edge cases (newborn, zero fee, zero photos, tiny budgets).

## Data and validation

The model is trained on the real competition starter data: `train.csv`,
14,993 listings, 24 columns (8,132 dogs, 6,861 cats; median age
3 months; 84% with no adoption fee; only 515 listings with any health
issue). Missing values are limited to Name (1,265) and Description (13);
there are no duplicate PetIDs and no exact duplicate rows. No
PetFinder.my website data was scraped or queried, and raw competition
data is not redistributed. Features are all replicable from the demo
form: breed, state, rescuer identity, and raw name/description text are
excluded by design (only "has a name" and description length are used),
so the model cannot memorise who listed the pet.

Validation is stratified 80/20 train/test (fit 10,196 / calibration
1,799 / test 2,998), with the scaler and Platt calibration fitted only
on training partitions. On the held-out test set (prevalence 49.7%) the
calibrated model reached **AUC 0.672, log loss 0.647, Brier 0.228**,
versus a prevalence baseline at AUC 0.500, log loss 0.693, Brier 0.250.
Calibration quintiles tracked observed rates closely (predicted
28.7/40.7/50.3/59.6/71.5% vs observed 29.8/39.6/49.2/57.1/73.0%).
Per-segment AUCs: cats 0.675 (n=1,337), dogs 0.663 (n=1,661), age
<6 months 0.631 (n=1,905), 6–24 months 0.675 (n=805), >24 months 0.691
(n=288), healthy 0.673 (n=2,896), unwell 0.662 (n=102 — small, read
with care). A grouped-by-rescuer holdout (1,063 rescuers, 2,999
listings, zero rescuer overlap) gave AUC 0.669, so performance is not
rescuer memorisation. The 34-feature set was chosen by 5-fold CV (AUC
0.643 → 0.663 over the 17-feature base); a gradient-boosting comparison
reached slightly higher AUC (0.673–0.678) but worse log loss/Brier and
no readable per-factor contributions, so the calibrated logistic model
ships. Largest standardised coefficients: under 3 months old −0.29,
dog +0.26, listing quantity +0.19, older age +0.19 — expected
directions, reported as associations.

## Who pays, and how money reaches shelters

Donors pay for a package attached to a specific pet; the platform's job
is matching and accounting. In production the payment rail is the
shelter's existing donation channel (bank transfer / e-wallet / card via
a payment provider), with Sponsor-a-Stay recording which package each
payment funded and reporting coverage back ("your RM 50 covered 6 days
of Milo's care"). Shelters set their own cost table. Anti-abuse basics:
packages are capped at the costed need, a pet leaves the queue when
funded or adopted, and shelters verify identity before payouts.

## Operating cost vs funds raised

Inference is 34 multiply-adds in the donor's browser. Hosting the
static files on a free tier costs effectively RM 0 at this scale; even
budgeting RM 25/month for a small paid tier and domain, that is
**≈ RM 25 per 1,000 monthly users** worst case; the live demo
runs on GitHub Pages' free tier, so actual hosting cost is RM 0. One converted sponsor at RM 50/month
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
- Add photo/description-quality features only if they earn their
  complexity in AUC and log loss.
- A/B test package framing with a real shelter before claiming impact.

## Links

- Live demo: https://catatanrodadua-ops.github.io/sponsor-a-stay/
- Public notebook: [Kaggle notebook URL]
- Code repository: https://github.com/catatanrodadua-ops/sponsor-a-stay
- Demo video (≤ 3 min): [YouTube URL]
