# Sponsor-a-Stay — production architecture

**Fund the Wait, Not Just the Wish.**

This document describes how the competition demo becomes a real
platform. The demo itself is deliberately one static offline HTML file
(~250 KB, no server, no paid API) whose fundraising layer is a
**transparent simulation**: sample shelters/pets, simulated donations
recorded only in the visitor's browser, clearly labelled on every
view. No real money moves in the demo, and no simulated figure is ever
presented as real. RM 0 is claimed **only** for that demo on free
static hosting — production is not RM 0, and its costs are itemised
below.

## What already runs for real in the demo

- The v4 model (0.4 × logistic regression + 0.6 × LightGBM, 60
  form-replicable features) runs client-side; grouped-by-rescuer
  5-fold CV AUC 0.6872, held-out test AUC 0.7042 (see README).
- Sample-pet risk, costed targets (food / medicine / vaccine /
  deworming / sterilisation / other care), sponsor packages, budget
  allocation (integer minor units, allocated + unspent = budget
  exactly), AI Rescue Priority components, share-link parameters,
  funnel counters, rate limiting and donation caps all execute in the
  browser against the same model and cost tables.
- Ranking defaults to risk-only because simulation on the real
  starter data showed it near-optimal for reaching pets that truly
  wait long; AI Rescue Priority (0.80 risk + 0.10 urgency + 0.10
  funding gap) is an opt-in fairness mode with components shown.

## Production system

### Components

- **Web app**: the same views (home, explore, pet profile, AI
  analysis, checkout, campaign, shelter/donor/admin dashboards,
  impact) as a server-rendered or SPA front end. Model inference can
  stay client-side (the exported ensemble is ~68 KB) so scoring a new
  pet needs no API call; the server re-scores on save for integrity.
- **API + database**: one small managed Postgres + a stateless API
  (any of the usual low-cost hosts). Money is integer minor units per
  currency everywhere; no floats for money.
- **Object storage** for real pet photos (uploaded by shelters,
  moderated), served via CDN. Competition photos are never used.
- **Payment provider** per country (e.g. a licensed gateway supporting
  FPX/e-wallets in Malaysia, QRIS/VA in Indonesia, cards/PayNow in
  Singapore). The platform never touches card data (hosted checkout /
  payment links), so PCI scope stays with the provider.

### Data model (sketch)

- `shelters(id, name, city, country, currency, verification_status,
  payout_account_ref, cost_table_json, created_at)`
- `users(id, role, email_hash, display_name, created_at)` — roles:
  `donor`, `shelter_admin`, `platform_admin`
- `pets(id, shelter_id, name, attributes_json, risk, risk_model_version,
  listed_at, status)` — status: `waiting | funded | adopted | hidden`
- `campaigns(id, pet_id, target_minor, currency, raised_minor,
  cost_breakdown_json, created_at, closed_at)`
- `donations(id, campaign_id, donor_id nullable, amount_minor,
  currency, provider, provider_ref, status, source_ref, created_at)`
  — status transitions only via verified provider webhooks
  (`pending → paid → refunded`); idempotency key per checkout.
- `payouts(id, shelter_id, amount_minor, currency, period, status)`
- `events(id, type, pet_id, source_ref, session_hash, created_at)` —
  engagement (visits/shares) stored separately from money, forever.
- `audit_log(id, actor, action, entity, before, after, created_at)`
- `flags(id, entity, reason, score, status, created_at)`

### Auth & authorisation

- Email magic-link or OAuth for donors (donating as guest allowed);
  shelter admins are invited per shelter; platform admins are few and
  MFA-required. Row-level checks: a shelter admin can only edit its
  own shelter/pets/cost table; donors see only their own history;
  admins see verification queue, flags and moderation.
- Shelter verification before any payout: registration document or
  equivalent, bank account name match, manual review, then
  `verification_status = verified`. Unverified shelters can list pets
  in draft but cannot receive money.

### Payment flow (real money path)

1. Donor picks a package/amount capped at the campaign's remaining
   costed need (server-enforced cap, same rule as the demo).
2. API creates a `donations` row (`pending`) and a provider checkout
   session / payment link with the campaign reference.
3. Provider webhook (signature-verified, idempotent) marks the
   donation `paid`; only then does `campaigns.raised_minor` increase,
   inside the same transaction. Engagement events never touch it.
4. Donor gets a receipt stating what the amount covers (days of care /
   vaccine / sterilisation) from the cost breakdown.
5. Payouts to verified shelters on a fixed cycle (e.g. weekly) with a
   per-pet statement; refunds reverse through the provider and the
   ledger. Fees are shown before payment, never hidden.

### Anti-abuse (server-side)

- Rate limits per IP/account on checkout creation and share-event
  ingestion; CAPTCHA/step-up on suspicious velocity; disposable-email
  and velocity checks for donor accounts.
- Donation caps at remaining need; duplicate webhook and replay
  protection; refund/chargeback monitoring per shelter.
- Click/share fraud: source refs are attribution only — they never
  create funds, rewards, or ranking boosts, so inflating them buys
  nothing. Suspicious patterns land in `flags` for admin review.
- Listing integrity: days-waiting derives from server `listed_at`,
  not shelter input; cost-table changes are audit-logged and capped
  to sane ranges; funded/adopted pets leave the queue automatically.
- Model integrity: server re-scores pets with the pinned model
  version; client-submitted risk values are ignored.

### AI fallback & operations

- If the model file fails to load, the UI falls back to the
  prevalence baseline with a visible notice rather than inventing a
  score; cost/package maths still works.
- Model updates ship as versioned exports with the same grouped-CV
  protocol; risk values store their model version.
- Backups: daily DB snapshots; static front end is redeployable from
  the repo at any time.

## Cost model (honest, per 1,000 monthly users)

| Scenario | Hosting + DB + storage | Per 1,000 users/mo | Payment fees |
|---|---|---|---|
| Competition demo (this repo) | GitHub Pages free tier | **RM 0** | none — simulation |
| Small production (≤1k users) | ~RM 25–60/mo managed stack + domain | ~RM 25–60 | ~1–3% per donation (provider) |
| Growing (10k users) | ~RM 150–400/mo | ~RM 15–40 | same % |

Who pays, three explicit options (chosen per deployment, shown to
donors): (a) donor covers the provider fee at checkout, (b) a
transparent platform fee percentage, or (c) a CSR sponsor underwrites
operations so 100% of donations reach shelters. Inference stays
client-side, so there is no per-request AI cost at any scale; the
expensive parts of fundraising are trust, verification and support,
which is what the operating budget above is for.

Multi-currency rule: each shelter prices its cost table in its own
currency from its own actual costs (the demo ships MYR/IDR/SGD/USD
default tables as planning assumptions). Cost tables are stored per
shelter (`shelterCosts[shelterId]` in the demo; a `shelter_cost_tables`
row per shelter in production) — one shelter's edits never overwrite
another's, even in the same currency. Switching a shelter's currency
loads that country's illustrative assumption table for that shelter
only; it never re-labels the old numbers with a new symbol, and the
defaults stay labelled "illustrative planning estimates" until the
shelter enters actual prices. Sample/demo shelters are labelled
"simulated verification"; only the production verification flow above
may set a real verified status. Donor-facing conversions, if shown,
are estimates with a dated rate; the official amount is always the
shelter's currency.
