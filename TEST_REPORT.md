# Sponsor-a-Stay — Test report / Laporan pengujian

Tested 2026-12-19 against the platform build after the per-shelter cost
table fix. Method: the real `index.html` (251,997 bytes, single file)
was driven in headless Chromium (Playwright chromium headless shell)
over CDP from a `file://` URL with a fresh browser profile — real
clicks, form input, hash navigation, reload, and device-metrics
emulation, with network requests recorded. Plus `node test_demo.js`
unit assertions. This is interaction testing, not syntax checking.

Ringkasan: 37 pemeriksaan browser, 37 PASS, 0 FAIL. Yang belum bisa
diuji di lingkungan ini ditandai NOT TESTED, bukan PASS.

## Fixes verified / Perbaikan terverifikasi

| # | Item | Status | Evidence |
|---|------|--------|----------|
| 1 | Cost table stored per `shelterId`; editing one shelter does not change another shelter in the same currency | PASS | Shelter B switched to MYR (same currency as shelter A); A's vaccine edited to RM 123 and saved; B's vaccine stayed RM 80. `localStorage` keys: `sh-ceria`, `sh-harapan` (no `MYR` key). Unit test: two shelters both on IDR, only the edited one's vaccine changed. Legacy per-currency storage migrates to per-shelter entries (unit test). |
| 2 | Sample-shelter status shown as simulated verification everywhere | PASS | "Simulated verification (sample shelter)" found in Explore cards, pet profile, shelter dashboard, and admin. ID: "Verifikasi simulasi (shelter contoh)". |
| 3 | Default cost tables labelled illustrative planning estimates | PASS | "Illustrative planning estimates — replace with the shelter's actual prices…" on shelter dashboard, pet profile cost breakdown, and Impact & Transparency. ID equivalent on shelter dashboard. |
| 4 | Switching a shelter's currency loads that currency's illustrative assumption table for that shelter only (added 2026-12-19, baseline verification) | PASS | Headless Chromium, shelter dashboard, real select change events. Shelter A (sh-harapan) MYR defaults: daily food cat 4.2, vaccine RM 80, sterilise cat 150, serious medicine 12. Vaccine custom-edited to 123 and saved. Switch MYR → IDR: fields became the IDR assumption table (12,000 / 150,000 / 400,000 / 40,000) — not the old numbers with a new symbol, and the custom 123 was discarded. Shelter B (sh-ceria, IDR) unchanged (12,000 / 150,000 / 400,000 / 40,000); shelter C (sh-harbour, SGD) unchanged (3 / 60 / 150 / 9). Switch A back IDR → MYR: MYR assumption table restored (4.2 / 80 / 150 / 12). Unit test in `test_demo.js` pins the same entry shape; full suite still passes, no regression in the 37 checks above. No code change was needed — behaviour already matched; baseline locked as-is. |

## Functional tests / Pengujian fungsi

| Feature | Status | Evidence / how tested |
|---------|--------|-----------------------|
| Home view opens | PASS | Tagline "Fund the Wait…" rendered; simulation banner shown. |
| Explore view opens | PASS | 12 sample pet cards rendered. |
| Pet profile opens (card link click) | PASS | Milo profile with risk 80.0%, cost breakdown, progress. |
| AI analysis view opens | PASS | 3-step tool + queue rendered (3 queued sample pets). |
| Checkout view opens (sponsor button) | PASS | Package radios + custom amount + pay button. |
| Campaign view opens | PASS | Share link `?pet=pet-milo&ref=share#/pet/pet-milo` generated. |
| Shelter dashboard opens | PASS | Pets, usage by category, cost table editor. |
| Donor dashboard opens | PASS | Simulated donation history shown. |
| Impact & Transparency opens | PASS | Method, cost, anti-abuse, limits sections. |
| Admin dashboard opens | PASS | Verification queue, flags, moderation list. |
| Navigation (all 7 nav links clicked) | PASS | Each click changed hash and showed exactly that view. |
| Simulated checkout works | PASS | RM 10.00 custom amount → "Simulated receipt … No real money moved." |
| Donation cannot exceed remaining need | PASS | RM 999,999 rejected: "more than the remaining target (RM 1,133.79)". |
| Funding progress changes with simulated donation | PASS | Milo RM 485.91 of RM 1,619.70 (30%) → RM 495.91 (31%) after RM 10. |
| Share tracking is not money | PASS | Landing `?pet=pet-sasa&ref=testshare` recorded visit `testshare: 1`; donation count unchanged (1 → 1). |
| Anti-abuse limits | PASS | Limit: flag `rapid-repeat` from 3rd donation within 60 s, block at 5 within 60 s. Test: 4 accepted, next blocked with rate-limit message; flag visible in Admin. Per-donation caps also unit-tested (MYR RM 10,000 / IDR Rp 10,000,000 / SGD S$ 1,000 / USD US$ 1,000). |
| Persistence after reload | PASS | After full page reload: donor history still shows Milo RM 10.00, shelter A's edited vaccine still RM 123, queue still 3 pets. |
| English UI | PASS | All views exercised in EN. |
| Bahasa Indonesia UI | PASS | Language switch re-rendered Explore/Shelter in ID incl. new labels ("Verifikasi simulasi…", "Estimasi perencanaan ilustratif — ganti dengan harga aktual shelter…"). i18n parity 275 = 275 keys (unit). |
| Mobile responsive (360 px) | PASS | Emulated 360×740: horizontal overflow 0 px; screenshot `screenshots/platform/mobile-360-explore.png` inspected visually. |
| Offline | PASS | Loaded from `file://`; network log for the whole session contains exactly one request (the file itself), zero external requests. WhatsApp share is a plain link, only fetched if clicked. |
| Model v4 unchanged | PASS | `model.js`/`model.json` byte-identical to pre-fix backup; Milo risk 80.0% matches the pinned 0.800468; `node test_demo.js` parity pin passes. |
| Unit tests (`node test_demo.js`) | PASS | Allocation invariant all ranking modes, per-shelter isolation, legacy migration, share round-trip, anti-abuse, i18n parity, category sums. |
| Build reproducible | PASS | `python3 build_demo.py` idempotent (same md5 twice), no external `<script src>`. |

## Not tested here / Belum teruji di sini

| Item | Status | Note |
|------|--------|------|
| Real screen reader (NVDA/VoiceOver/TalkBack) | NOT TESTED | No assistive tech in this environment; ARIA/labels checked in DOM only. |
| Physical Android/iOS device | NOT TESTED | 360 px was Chromium device emulation, not real hardware. |
| Keyboard-only walkthrough by a human | NOT TESTED | Focus styles exist; not driven end-to-end by keyboard in this run. |
| Real payment / backend / auth | NOT TESTED | Does not exist in the demo by design — transparent simulation; production path in `ARCHITECTURE.md`. |
| WhatsApp share target page | NOT TESTED | Link format generated; external site not opened (offline test). |
