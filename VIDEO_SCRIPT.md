# Sponsor-a-Stay — demo video script (≤ 3 minutes)

Target runtime: **about 2 minutes 30 seconds** (370 narration words).
Narration is in English for the judges; production notes are in Bahasa
Indonesia. Every number below matches `metrics.json` / `WRITEUP.md`
(real starter data, v3). Do not add claims beyond these.

## Narration + shot list

### 0:00–0:25 — The problem
**On screen:** Title card "Sponsor-a-Stay — fund the wait, not just the
wish", then the demo home screen.

> "Shelters don't only need adopters. They need to survive the wait.
> In the starter data — 14,993 listings — 49.7 percent of pets were
> still waiting after about a month, and 28 percent after 100 days.
> Every waiting day costs food, care, and a kennel. A generic Donate
> button doesn't tell a donor whose wait is longest, or what a small
> amount actually buys."

### 0:25–0:45 — The idea
**On screen:** Scroll the three steps slowly; highlight step numbers.

> "Sponsor-a-Stay turns that wait into something a donor can fund.
> Our brief was: detailed and precise, but still simple and easy to
> access. Three steps. Enter the pet. See the risk and the cost.
> Split a budget."

### 0:45–1:35 — Live demo, steps 1–2
**On screen:** Fill the form with one example pet (labelled as an
example on screen). Submit. Zoom on the risk result, its honest range,
the top factors, then the cost line items and sponsor packages.

> "Step one: only the basics up front — type, age, size, health,
> photos, vaccination, deworming, sterilisation. Optional details
> fold away.
>
> Step two: an ensemble model over 60 listing features estimates the
> probability this pet is still waiting after roughly a month — with
> its honest range and the factors pushing risk up and down. Risk maps
> to expected days from the data itself, and a transparent,
> shelter-editable cost table turns that into a ringgit figure.
> Sponsor packages — seven or thirty days of care, vaccination,
> sterilisation, or the full expected stay — are one tap each."

### 1:35–2:00 — Live demo, step 3
**On screen:** Enter a monthly budget (e.g. RM 150), show the allocation
across the queue, then change it to RM 5 to show exact small-budget
handling. Allocated + unspent must visibly equal the budget.

> "Step three: a monthly budget is allocated across a campaign queue,
> highest risk first. All money is integer sen, so allocated plus
> unspent always equals the budget exactly — even a five-ringgit
> budget, allocated in full as partial funding."

### 2:00–2:30 — Validation and cost
**On screen:** Notebook / metrics view: AUC, calibration, grouped
holdout. Then the offline demo on a phone-width screen.

> "Breed enters only as a coarse group a shelter can pick, and
> rescuer identity and raw text are never used — it cannot memorise
> who listed the pet. On held-out data it reached AUC 0.704 against
> a 0.500 baseline, and 0.687 in grouped cross-validation where
> every fold's rescuers were unseen. Pets predicted at about 74
> percent risk really waited about 75 percent of the time.
>
> The app is about 173 kilobytes, works offline in English and Bahasa
> Indonesia, with no server and no paid API — effectively zero ringgit
> to run, RM 25 per thousand monthly users worst case."

### 2:30–2:45 — Close
**On screen:** Back to the sponsor packages; end card with demo URL,
notebook, and repository links:
https://catatanrodadua-ops.github.io/sponsor-a-stay/
https://github.com/catatanrodadua-ops/sponsor-a-stay

> "We claim no fundraising lift until it's tested with a real shelter.
> What Sponsor-a-Stay already provides is the trust and specificity
> fundraising needs: a named pet, an honest risk, a costed wait, and a
> package a donor can actually fund. Fund the wait, not just the wish."

## Production notes (Bahasa Indonesia)

- Rekam layar demo langsung (bukan slide), kursor bergerak pelan;
  zoom pada angka risiko, rentang ketidakpastian, dan total budget.
- Hewan di demo adalah contoh dan sudah berlabel contoh — jangan
  disebut hewan asli.
- Tampilkan sekali tampilan lebar HP (±360 px) dan navigasi keyboard
  sekilas untuk bukti aksesibilitas; jangan klaim sudah diuji screen
  reader (belum — ada di checklist README).
- Subtitle Inggris wajib (banyak juri menonton tanpa suara).
- Jangan tampilkan data mentah lomba, username/password, atau tab lain.
- Akhiri dengan URL demo (https://catatanrodadua-ops.github.io/sponsor-a-stay/),
  notebook publik (menyusul setelah upload Kaggle), dan repo (https://github.com/catatanrodadua-ops/sponsor-a-stay).
- Durasi final harus ≤ 3:00; kalau narasi terasa cepat, potong kalimat
  di bagian 2:00–2:30 dulu, bukan bagian demo.


## Catatan video final (setelah redesign platform)

Video asuransi versi kalkulator 3-langkah sudah dibuat
(`demo-video-insurance.mp4`). Video final harus menampilkan platform
baru: homepage tagline "Fund the Wait, Not Just the Wish", explore +
profil hewan (label simulasi terlihat), checkout simulasi, share
WhatsApp, dashboard shelter/donatur, lalu analisis AI 3 langkah dan
metrik jujur. Tetap ≤3 menit, sebut eksplisit bahwa donasi di demo
adalah simulasi dan tidak ada uang nyata yang bergerak.
