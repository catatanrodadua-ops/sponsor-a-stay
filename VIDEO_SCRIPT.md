# Sponsor-a-Stay — final demo video script (≤ 3 minutes)

Final platform cut: `demo-video-final.mp4`, 1600×900, English TTS
narration (one voice), burned-in English subtitles, real headless-
Chromium captures of the running 10-view platform (not mockups).
Published: https://youtu.be/iTfckPIk1ow (initial cut https://youtu.be/bWPG2kh_qOo kept as backup).
Every number matches `metrics.json` / `WRITEUP.md`.

## Narration + shot list

### 0:00–0:15 — Problem + tagline
**On screen:** `cover` capture of the live platform.

> "Shelters don't only need adopters. They need to survive the wait. In 14,993 real starter listings, 49.7% of pets were still waiting after about a month. Sponsor-a-Stay: fund the wait, not just the wish."

### 0:15–0:29 — Homepage
**On screen:** `01-home` capture of the live platform.

> "This is the live platform: one offline file, in English and Bahasa Indonesia. A real model estimates whose wait will be longest, prices that wait honestly, and turns it into sponsor packages anyone can fund."

### 0:29–0:42 — Explore
**On screen:** `02-explore` capture of the live platform.

> "Explore ranks sample pets by long-stay risk, computed live by the model from each pet's own attributes. Every shelter and pet here is labelled a sample, and the simulation banner never leaves the screen."

### 0:42–0:55 — Pet profile
**On screen:** `03-pet-profile` capture of the live platform.

> "Milo is an adult mixed-breed dog, waiting 67 days. His profile shows the risk, the funding target, and exactly what the money covers: food, medicine, vaccination, deworming, sterilisation."

### 0:55–1:06 — Cost labels
**On screen:** `03b-pet-cost` capture of the live platform.

> "Those costs are labelled illustrative planning estimates, from a table each shelter owns and edits in its own currency. Switching currency loads that country's assumption table. It never just swaps the symbol."

### 1:06–1:16 — AI analysis form
**On screen:** `04-analysis-form` capture of the live platform.

> "Shelters can also analyse any new pet. The original three-step tool is unchanged: enter the basics, with breed only as a coarse group a shelter can pick."

### 1:16–1:29 — AI result
**On screen:** `05-analysis-result` capture of the live platform.

> "A logistic regression and LightGBM ensemble over 60 features estimates the chance of still waiting after a month, with an honest range and the factors pushing risk up or down. Treat the number as an estimate, not a promise."

### 1:29–1:40 — Checkout simulation
**On screen:** `06-checkout` capture of the live platform.

> "Sponsor packages price seven or thirty days of care. Checkout here is a labelled simulation: no payment is taken, no card is asked for, and donations are recorded only on this device."

### 1:40–1:50 — Share-to-Sponsor
**On screen:** `07-campaign` capture of the live platform.

> "Share to Sponsor gives each pet a campaign link for WhatsApp and social posts. Visits and conversions are tracked separately. Engagement is never counted as money raised."

### 1:50–2:04 — Shelter dashboard
**On screen:** `08-shelter` capture of the live platform.

> "Each shelter dashboard edits only its own cost table, stored per shelter. Sample shelters say simulated verification, never pretending a real check happened. Anti-abuse limits flag and block rapid repeat donations."

### 2:04–2:23 — Validation
**On screen:** `09-impact` capture of the live platform.

> "Validation is stated plainly. Grouped cross-validation, where every fold's rescuers were unseen, reached AUC 0.687. Held-out test AUC was 0.704, and pets predicted near 74% really waited about 75% of the time."

### 2:23–2:36 — Operating cost
**On screen:** `09b-impact-cost` capture of the live platform.

> "Running cost is equally plain. This demo is RM 0 per 1,000 users on free static hosting, and zero is claimed only for the demo. Production is budgeted separately, with payment fees stated up front."

### 2:36–2:53 — Close + URLs
**On screen:** `endcard` capture of the live platform.

> "We claim no fundraising lift until it is tested with a real shelter. What exists today is provable: a named pet, an honest risk, a costed wait, and a package a donor can fund. Try the live demo, read the notebook, inspect the code. Fund the wait, not just the wish."

## Production notes (Bahasa Indonesia)

- Visual: tangkapan interaksi nyata platform dari Chromium headless
  (file://, profil segar), zoom/pan ringan + fade antar segmen.
- Narasi TTS Inggris satu suara, subtitle Inggris burn-in.
- Screenshot galeri final: `screenshots/final/` (8 PNG).
- Upload YouTube menunggu akun James; jangan hapus link video awal
  di WRITEUP.md sebelum video final ter-upload.
