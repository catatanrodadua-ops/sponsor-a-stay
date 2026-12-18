// Sponsor-a-Stay v3 demo logic (real starter-data model).
// Detailed and precise, but simple: 3 steps, plain language, honest
// uncertainty, money in whole sen. Pure functions first (unit-testable in
// Node, mirrored in train_model.py), DOM wiring at the bottom.
// No network, no paid APIs, works offline from file://.
(function (root) {
  "use strict";

  // ---------------------------------------------------------- pure core --
  function roundHalfUp(x) { return Math.floor(x + 0.5); }

  // Mirror of featurise_pet() in train_model.py - keep the two in sync.
  function featurise(p) {
    return [
      p.type === "dog" ? 1 : 0,
      Math.log1p(Math.max(0, p.ageMonths)),
      p.gender === "male" ? 1 : 0,
      p.gender === "female" ? 1 : 0,
      p.maturitySize || 2,
      p.furLength || 1,
      p.vaccinated === "yes" ? 1 : 0,
      p.vaccinated === "no" ? 1 : 0,
      p.dewormed === "yes" ? 1 : 0,
      p.sterilized === "yes" ? 1 : 0,
      p.health || 1,
      Math.min(10, Math.max(1, p.quantity || 1)),
      Math.log1p(Math.max(0, p.fee || 0)),
      Math.min(5, Math.max(0, p.videoAmt || 0)),
      Math.min(15, Math.max(0, p.photoAmt || 0)),
      Math.log1p(Math.max(0, p.descriptionLen || 0)),
      p.colorCount || 1,
      p.gender === "mixed" ? 1 : 0,
      p.dewormed === "no" ? 1 : 0,
      p.sterilized === "no" ? 1 : 0,
      p.vaccinated === "not-sure" ? 1 : 0,
      (p.hasName != null ? p.hasName
        : String(p.name || "").trim() !== "") ? 1 : 0,
      p.ageMonths < 3 ? 1 : 0,
      p.ageMonths > 60 ? 1 : 0,
      (p.photoAmt || 0) === 0 ? 1 : 0,
      (p.fee || 0) === 0 ? 1 : 0,
      (p.type === "dog" ? 1 : 0) * Math.log1p(Math.max(0, p.ageMonths)),
      Math.log1p(Math.min(10, Math.max(1, p.quantity || 1))),
      p.health === 2 ? 1 : 0,
      p.health === 3 ? 1 : 0,
      p.maturitySize === 1 ? 1 : 0,
      (p.maturitySize || 2) >= 3 ? 1 : 0,
      Math.pow(Math.log1p(Math.max(0, p.descriptionLen || 0)), 2),
      (p.photoAmt || 0) >= 6 ? 1 : 0,
    ];
  }

  function rawLogit(p, model) {
    var x = featurise(p), z = model.bias;
    for (var i = 0; i < x.length; i++) {
      z += model.weights[i] * (x[i] - model.mean[i]) / model.scale[i];
    }
    return z;
  }

  // Calibrated probability (Platt scaling fitted in train_model.py).
  function predictRisk(p, model) {
    var z = model.calibration.a * rawLogit(p, model) + model.calibration.b;
    z = Math.max(-35, Math.min(35, z));
    return 1 / (1 + Math.exp(-z));
  }

  // Honest uncertainty: the calibration bin this probability falls in,
  // with the observed rate and its Wilson 95% interval from the test set.
  function riskInterval(risk, model) {
    var bins = model.calibration_bins || [];
    for (var i = 0; i < bins.length; i++) {
      if (risk >= bins[i].p_min &&
          (risk < bins[i].p_max || i === bins.length - 1)) return bins[i];
    }
    return bins[bins.length - 1] || null;
  }

  // Per-feature push on the logit: positive raises risk, negative lowers.
  function contributions(p, model) {
    var x = featurise(p);
    return model.features.map(function (f, i) {
      return { feature: f,
               value: model.weights[i] * (x[i] - model.mean[i]) / model.scale[i] };
    }).sort(function (a, b) { return Math.abs(b.value) - Math.abs(a.value); });
  }

  var DEFAULT_COSTS_SEN = {
    daily_base: { cat: 600, dog: 900 },
    size_multiplier: { "1": 0.8, "2": 1.0, "3": 1.35, "4": 1.7 },
    health_daily_extra: { "1": 0, "2": 400, "3": 1200 },
    vaccine: 8000, deworm: 3000,
    sterilize: { cat: 15000, dog: 25000 },
  };

  function expectedDays(risk, model) {
    var f = (model && model.days_formula) || { base: 12, span: 88 };
    return roundHalfUp(f.base + f.span * risk);
  }

  // All money integer sen. Mirror of estimate_need_sen() in train_model.py.
  function estimateNeed(p, risk, model, interval) {
    var costs = (model && model.costs_sen) || DEFAULT_COSTS_SEN;
    var baseSen = costs.daily_base[p.type];
    var sizeMult = costs.size_multiplier[String(p.maturitySize || 2)];
    var healthSen = costs.health_daily_extra[String(p.health || 1)];
    var qty = p.quantity || 1;
    var dailySen = roundHalfUp((baseSen * sizeMult + healthSen) * qty);
    var days = expectedDays(risk, model);
    var oneOff = [];
    if (p.vaccinated !== "yes") oneOff.push({ key: "vaccine", sen: costs.vaccine });
    if (p.dewormed !== "yes") oneOff.push({ key: "deworm", sen: costs.deworm });
    if (p.sterilized !== "yes") {
      oneOff.push({ key: "sterilize", sen: costs.sterilize[p.type] });
    }
    var oneOffSen = oneOff.reduce(function (s, i) { return s + i.sen; }, 0);
    var need = {
      dailySen: dailySen, expectedDays: days, oneOff: oneOff,
      oneOffSen: oneOffSen, staySen: dailySen * days,
      totalSen: dailySen * days + oneOffSen,
      breakdown: { baseSen: baseSen, sizeMult: sizeMult,
                   healthSen: healthSen, quantity: qty },
    };
    if (interval) {
      need.daysLow = expectedDays(interval[0], model);
      need.daysHigh = expectedDays(interval[1], model);
      need.totalLowSen = dailySen * need.daysLow + oneOffSen;
      need.totalHighSen = dailySen * need.daysHigh + oneOffSen;
    }
    return need;
  }

  function sponsorPackages(need) {
    var pkgs = [
      { key: "days7", sen: need.dailySen * 7 },
      { key: "days30", sen: need.dailySen * 30 },
    ];
    need.oneOff.forEach(function (i) { pkgs.push({ key: i.key, sen: i.sen }); });
    pkgs.push({ key: "full", sen: need.totalSen, days: need.expectedDays });
    return pkgs;
  }

  // Highest risk first, name breaks ties. Invariant, to the sen:
  // sum(plan.sen) + unspentSen === budgetSen. No dust threshold: even a
  // RM 5 budget is allocated in full (partial funding is shown as such).
  function allocateBudget(queue, budgetSen) {
    var sorted = queue.slice().sort(function (a, b) {
      if (b.risk !== a.risk) return b.risk - a.risk;
      return a.name < b.name ? -1 : a.name > b.name ? 1 : 0;
    });
    var left = Math.max(0, Math.floor(budgetSen)), plan = [];
    sorted.forEach(function (item) {
      if (left <= 0) return;
      var give = Math.min(left, item.need.totalSen);
      if (give > 0) {
        plan.push({ name: item.name, risk: item.risk, sen: give,
          coversPct: roundHalfUp(1000 * give / item.need.totalSen) / 10,
          // Allocation pays daily care first, then one-offs, so days
          // covered can never exceed the expected stay.
          daysCovered: Math.min(item.need.expectedDays,
                                Math.floor(give / item.need.dailySen)) });
        left -= give;
      }
    });
    return { plan: plan, allocatedSen: budgetSen - left, unspentSen: left };
  }

  // Parse "150", "150.5", "150.55" -> sen. Anything else -> null, so the
  // UI can show a specific error instead of silently rounding money.
  function parseMoneySen(text) {
    if (typeof text !== "string") return null;
    var m = /^\s*(\d+)(?:\.(\d{1,2}))?\s*$/.exec(text);
    if (!m) return null;
    return parseInt(m[1], 10) * 100 +
      (m[2] ? parseInt((m[2] + "0").slice(0, 2), 10) : 0);
  }

  function formatRM(sen) {
    var sign = sen < 0 ? "-" : "";
    var abs = Math.abs(Math.round(sen));
    var ringgit = String(Math.floor(abs / 100))
      .replace(/\B(?=(\d{3})+(?!\d))/g, ",");
    var cents = String(abs % 100);
    if (cents.length < 2) cents = "0" + cents;
    return sign + "RM " + ringgit + "." + cents;
  }

  // Validate raw form strings. Returns {ok, errors:{field:code}, pet}.
  // Codes: required | integer | range | money | toolong.
  function validatePet(raw) {
    var errors = {};
    function intField(field, min, max) {
      var v = String(raw[field] == null ? "" : raw[field]).trim();
      if (v === "") { errors[field] = "required"; return null; }
      if (!/^-?\d+$/.test(v)) { errors[field] = "integer"; return null; }
      var n = parseInt(v, 10);
      if (n < min || n > max) { errors[field] = "range"; return null; }
      return n;
    }
    var name = String(raw.name || "").trim();
    if (name.length > 60) errors.name = "toolong";
    var age = intField("age", 0, 240);
    var photo = intField("photo", 0, 30);
    var quantity = intField("quantity", 1, 10);
    var video = intField("video", 0, 5);
    var colors = intField("colors", 1, 3);
    var feeSen = parseMoneySen(String(raw.fee == null ? "" : raw.fee));
    if (feeSen === null) errors.fee = "money";
    else if (feeSen > 10000000) errors.fee = "range";
    if (Object.keys(errors).length) return { ok: false, errors: errors };
    return { ok: true, errors: {}, pet: {
      name: name || "", hasName: name !== "", type: raw.type, ageMonths: age,
      gender: raw.gender, maturitySize: +raw.size, furLength: +raw.fur,
      vaccinated: raw.vaccinated, dewormed: raw.dewormed,
      sterilized: raw.sterilized, health: +raw.health,
      quantity: quantity, fee: feeSen / 100, videoAmt: video,
      photoAmt: photo, descriptionLen: String(raw.desc || "").length,
      colorCount: colors,
    } };
  }

  var api = { featurise: featurise, predictRisk: predictRisk,
    riskInterval: riskInterval, contributions: contributions,
    estimateNeed: estimateNeed, sponsorPackages: sponsorPackages,
    allocateBudget: allocateBudget, parseMoneySen: parseMoneySen,
    formatRM: formatRM, validatePet: validatePet,
    expectedDays: expectedDays, roundHalfUp: roundHalfUp };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.SponsorApp = api;

  // ------------------------------------------------------------ browser --
  if (typeof document === "undefined") return;
  var model = root.SPONSOR_MODEL;

  var STRINGS = {
    en: {
      skip: "Skip to step 1",
      title: "Sponsor-a-Stay — fund the wait, not just the wish",
      metaDesc: "Predicts which shelter pets wait longest, prices that wait in Malaysian ringgit (RM), and turns it into sponsor packages a donor can fund.",
      langGroup: "Language",
      badgeReal: "🐾 Demo — sample pets, model trained on 14,993 real starter listings",
      badgeSynthetic: "🐾 Demo — sample pets, synthetic-data model",
      lead: "Some pets wait months for a home, and every waiting day costs the shelter money. This tool estimates which pets will wait longest, prices that wait in Malaysian ringgit (RM), and turns it into a sponsor package a donor can fund.",
      step1short: "Enter the pet", step2short: "See risk & cost",
      step3short: "Pick a package / budget",
      step1h: "Step 1 — Enter the pet",
      step1hint: "Only the basics are needed. Everything is calculated in your browser; nothing is sent anywhere.",
      name: "Pet name", nameplaceholder: "e.g. Milo — or leave blank", namehint: "Leave blank if the listing has no name — the model uses that too.", type: "Type", dog: "Dog", cat: "Cat",
      age: "Age (months)", agehint: "0 for a newborn. 12 months = 1 year.",
      size: "Size when fully grown", small: "Small", medium: "Medium",
      large: "Large", xlarge: "Extra large",
      health: "Health", healthy: "Healthy",
      minor: "Minor injury / illness", serious: "Serious injury / illness",
      photos: "Photos in the listing",
      vaccinated: "Vaccinated?", dewormed: "Dewormed?",
      sterilized: "Sterilised?",
      yes: "Yes", no: "No", notsure: "Not sure",
      more: "More details (optional)", gender: "Gender", male: "Male",
      female: "Female", mixed: "Mixed litter", fur: "Fur length",
      short: "Short", long: "Long", quantity: "Animals in this listing",
      fee: "Adoption fee (RM)", videos: "Videos in the listing",
      colors: "Number of colours", desc: "Listing description",
      deschint: "Only its length is used by the model.",
      descDefault: "Friendly and gentle, litter trained, looking for a patient home.",
      assess: "See risk & cost →",
      step2h: "Step 2 — Risk, cost, and sponsor packages",
      addqueue: "Add this pet to the campaign queue ↓",
      addqueuehintFirst: "Assess your pet in step 1 first — then you can add it to the queue.",
      addqueuehintStale: "The form changed since the last assessment. Press \u201CSee risk & cost\u201D again before adding this pet.",
      step3h: "Step 3 — Split a monthly budget",
      step3hint: "The budget funds the highest-risk pets first. Every sen is accounted for: allocated + unspent = your budget.",
      budget: "Monthly budget (RM)", budgetslider: "Or slide",
      budgetsliderhint: "The slider covers RM 0–1,000 for quick changes. Type a larger amount above (up to RM 100,000); the slider then stays at its maximum.",
      methodh: "How it works",
      unnamed: "Unnamed pet", sample: "sample",
      riskOf: function (n) { return n + " — long-stay risk"; },
      bandLow: "● Lower risk", bandMed: "◐ Medium risk",
      bandHigh: "▲ High risk",
      interval: function (pct, lo, hi, obs, n) {
        return "About <b>" + pct + "%</b> chance of a slow adoption " +
          "(still waiting after ~1 month). Honest range: pets scored " +
          "like this in our test set actually waited long <b>" + obs +
          "%</b> of the time (95% interval " + lo + "–" + hi + "%, n=" +
          n + "). Treat the single number as an estimate, not a promise.";
      },
      factorsUp: "Pushing risk up", factorsDown: "Pushing risk down",
      costTitle: "What the wait costs (planning assumptions)",
      colItem: "Item", colCalc: "How it is worked out", colAmt: "Amount",
      dailyCare: "Food & care per day",
      dailyCalc: function (b, m, h, q) {
        return b + " base × " + m + " size" +
          (h ? " + " + h + " health extra" : "") +
          (q > 1 ? ", × " + q + " animals" : "") + ", rounded to the sen";
      },
      stay: function (d) { return "Expected remaining stay (" + d + " days)"; },
      stayCalc: function (daily, d) { return daily + " × " + d + " days"; },
      stayRange: function (lo, hi, tlo, thi) {
        return "Using the risk range instead: " + lo + "–" + hi +
          " days, " + tlo + "–" + thi + " in total.";
      },
      vaccine: "Vaccination (one-off)", deworm: "Deworming (one-off)",
      sterilize: "Sterilisation (one-off)",
      total: "Total funding need",
      assumptions: "Cost figures are transparent planning assumptions a shelter can replace with its own prices — they are not measured shelter prices. Expected days = 12 + 82 × risk (derived from the starter data: fast listings averaged ~12 days, slow ones ~94 with a stated 120-day cap), rounded to the nearest day.",
      pkgLegend: "Choose a sponsor package",
      days7: "7 days of food & care", days30: "30 days of food & care",
      full: function (d) { return "Full expected stay (" + d + " days)"; },
      pkgChosen: function (label, amt, name) {
        return "You chose <b>" + label + "</b> for " + name + ": <b>" +
          amt + "</b>. In production this is paid through the shelter's " +
          "own donation channel; this demo takes no payment.";
      },
      queueEmpty: "The queue is empty. Assess a pet above and add it, or reload the page to bring back the sample pets.",
      allocated: function (amt, pct, days) {
        return "gets <b>" + amt + "</b> — covers " + pct +
          "% of its need (about " + days + " days of care)";
      },
      needLine: function (risk, need) {
        return "risk " + risk + "% · need " + need;
      },
      remove: "Remove",
      budgetSummary: function (alloc, unspent, budget) {
        return "Allocated <b>" + alloc + "</b> + unspent <b>" + unspent +
          "</b> = your budget <b>" + budget + "</b>. Exact to the sen.";
      },
      errRequired: "This field is needed — please fill it in.",
      errInteger: "Please enter a whole number (no decimals).",
      errRange: function (min, max) {
        return "Please enter a number between " + min + " and " + max + ".";
      },
      errMoney: "Please enter an amount like 50 or 50.50 (ringgit, max 2 decimal places).",
      errToolong: "Please keep the name under 60 characters.",
      errBudget: "Please enter a budget like 150 or 150.50 (RM 0 to RM 100,000).",
      dataWarnReal: "Model trained on the real competition starter data (14,993 historical listings; sample pets above are illustrative). Historical listings are not live shelter data, and associations are not causal effects.",
      modelNoteReal: " (held-out test, real starter data).",
      modelNoteSynthetic: " (synthetic pipeline check only).",
      dataWarnSynthetic: "⚠️ This build's model was trained on clearly-labelled synthetic data because no real starter dataset was attached. Metrics below validate the pipeline, not real-world performance.",
    },
    id: {
      skip: "Lompat ke langkah 1",
      title: "Sponsor-a-Stay — danai masa menunggu, bukan sekadar harapan",
      metaDesc: "Memperkirakan hewan shelter mana yang paling lama menunggu, menghitung biayanya dalam ringgit Malaysia (RM), lalu mengubahnya jadi paket sponsor yang bisa didanai donatur.",
      langGroup: "Bahasa",
      badgeReal: "🐾 Demo — hewan contoh, model dilatih dari 14.993 listing starter asli",
      badgeSynthetic: "🐾 Demo — hewan contoh, model data sintetis",
      lead: "Ada hewan yang menunggu berbulan-bulan untuk dapat rumah, dan setiap hari menunggu itu menghabiskan biaya shelter. Alat ini memperkirakan hewan mana yang paling lama menunggu, menghitung biayanya dalam ringgit Malaysia (RM), lalu mengubahnya jadi paket sponsor yang bisa didanai donatur.",
      step1short: "Isi data hewan", step2short: "Lihat risiko & biaya",
      step3short: "Pilih paket / budget",
      step1h: "Langkah 1 — Isi data hewan",
      step1hint: "Cukup data dasarnya saja. Semua dihitung di browser kamu; tidak ada data yang dikirim ke mana pun.",
      name: "Nama hewan", nameplaceholder: "mis. Milo — atau kosongkan saja", namehint: "Kosongkan bila listing tidak punya nama — itu juga dipakai model.", type: "Jenis", dog: "Anjing", cat: "Kucing",
      age: "Umur (bulan)", agehint: "0 untuk yang baru lahir. 12 bulan = 1 tahun.",
      size: "Ukuran saat dewasa", small: "Kecil", medium: "Sedang",
      large: "Besar", xlarge: "Sangat besar",
      health: "Kesehatan", healthy: "Sehat",
      minor: "Luka / sakit ringan", serious: "Luka / sakit serius",
      photos: "Jumlah foto di listing",
      vaccinated: "Sudah divaksin?", dewormed: "Sudah obat cacing?",
      sterilized: "Sudah steril?",
      yes: "Ya", no: "Tidak", notsure: "Tidak tahu",
      more: "Detail tambahan (opsional)", gender: "Jenis kelamin",
      male: "Jantan", female: "Betina", mixed: "Campuran (satu litter)",
      fur: "Panjang bulu", short: "Pendek", long: "Panjang",
      quantity: "Jumlah hewan di listing ini",
      fee: "Biaya adopsi (RM)", videos: "Jumlah video di listing",
      colors: "Jumlah warna", desc: "Deskripsi listing",
      deschint: "Model hanya memakai panjang teksnya.",
      descDefault: "Ramah dan lembut, sudah terlatih buang air di tempatnya, mencari rumah yang sabar.",
      assess: "Lihat risiko & biaya →",
      step2h: "Langkah 2 — Risiko, biaya, dan paket sponsor",
      addqueue: "Tambahkan hewan ini ke antrean kampanye ↓",
      addqueuehintFirst: "Nilai dulu hewanmu di langkah 1 — setelah itu bisa ditambahkan ke antrean.",
      addqueuehintStale: "Formulir berubah sejak penilaian terakhir. Tekan \u201CLihat risiko & biaya\u201D lagi sebelum menambahkan hewan ini.",
      step3h: "Langkah 3 — Bagi budget bulanan",
      step3hint: "Budget dipakai untuk hewan berisiko tertinggi dulu. Semua sen terhitung: teralokasi + sisa = budget kamu.",
      budget: "Budget bulanan (RM)", budgetslider: "Atau geser",
      budgetsliderhint: "Slider mencakup RM 0–1.000 untuk perubahan cepat. Ketik jumlah yang lebih besar di atas (sampai RM 100.000); slider akan mentok di maksimumnya.",
      methodh: "Cara kerjanya",
      unnamed: "Hewan tanpa nama", sample: "contoh",
      riskOf: function (n) { return n + " — risiko lama menunggu"; },
      bandLow: "● Risiko lebih rendah", bandMed: "◐ Risiko sedang",
      bandHigh: "▲ Risiko tinggi",
      interval: function (pct, lo, hi, obs, n) {
        return "Peluang adopsi lambat (masih menunggu setelah ~1 bulan) " +
          "sekitar <b>" + pct + "%</b>. Rentang jujurnya: hewan dengan " +
          "skor seperti ini di data uji kami benar-benar lama menunggu " +
          "<b>" + obs + "%</b> (interval 95%: " + lo + "–" + hi + "%, " +
          "n=" + n + "). Anggap angka tunggalnya sebagai perkiraan, " +
          "bukan janji.";
      },
      factorsUp: "Mendorong risiko naik", factorsDown: "Mendorong risiko turun",
      costTitle: "Biaya selama menunggu (asumsi perencanaan)",
      colItem: "Item", colCalc: "Cara menghitungnya", colAmt: "Jumlah",
      dailyCare: "Makan & perawatan per hari",
      dailyCalc: function (b, m, h, q) {
        return "dasar " + b + " × ukuran " + m +
          (h ? " + tambahan kesehatan " + h : "") +
          (q > 1 ? ", × " + q + " hewan" : "") +
          ", dibulatkan ke sen terdekat";
      },
      stay: function (d) { return "Perkiraan sisa tinggal (" + d + " hari)"; },
      stayCalc: function (daily, d) { return daily + " × " + d + " hari"; },
      stayRange: function (lo, hi, tlo, thi) {
        return "Kalau memakai rentang risiko: " + lo + "–" + hi +
          " hari, total " + tlo + "–" + thi + ".";
      },
      vaccine: "Vaksinasi (sekali bayar)", deworm: "Obat cacing (sekali bayar)",
      sterilize: "Sterilisasi (sekali bayar)",
      total: "Total kebutuhan dana",
      assumptions: "Angka biaya adalah asumsi perencanaan yang transparan dan bisa diganti shelter dengan harga mereka sendiri — bukan harga shelter yang terukur. Perkiraan hari = 12 + 82 × risiko (diturunkan dari data starter: listing cepat rata-rata ~12 hari, yang lambat ~94 dengan batas asumsi 120 hari), dibulatkan ke hari terdekat.",
      pkgLegend: "Pilih paket sponsor",
      days7: "Makan & perawatan 7 hari", days30: "Makan & perawatan 30 hari",
      full: function (d) { return "Seluruh perkiraan tinggal (" + d + " hari)"; },
      pkgChosen: function (label, amt, name) {
        return "Kamu memilih <b>" + label + "</b> untuk " + name + ": <b>" +
          amt + "</b>. Di versi produksi ini dibayar lewat kanal donasi " +
          "shelter sendiri; demo ini tidak menerima pembayaran.";
      },
      queueEmpty: "Antrean kosong. Nilai hewan di atas lalu tambahkan, atau muat ulang halaman untuk mengembalikan hewan contoh.",
      allocated: function (amt, pct, days) {
        return "mendapat <b>" + amt + "</b> — menutup " + pct +
          "% kebutuhannya (sekitar " + days + " hari perawatan)";
      },
      needLine: function (risk, need) {
        return "risiko " + risk + "% · kebutuhan " + need;
      },
      remove: "Hapus",
      budgetSummary: function (alloc, unspent, budget) {
        return "Teralokasi <b>" + alloc + "</b> + sisa <b>" + unspent +
          "</b> = budget kamu <b>" + budget + "</b>. Pas sampai sen.";
      },
      errRequired: "Kolom ini perlu diisi.",
      errInteger: "Masukkan bilangan bulat (tanpa desimal).",
      errRange: function (min, max) {
        return "Masukkan angka antara " + min + " dan " + max + ".";
      },
      errMoney: "Masukkan jumlah seperti 50 atau 50.50 (ringgit, maks 2 angka desimal).",
      errToolong: "Nama maksimal 60 karakter.",
      errBudget: "Masukkan budget seperti 150 atau 150.50 (RM 0 sampai RM 100.000).",
      dataWarnReal: "Model dilatih dari data starter asli lomba (14.993 listing historis; hewan contoh di atas hanya ilustrasi). Listing historis bukan data shelter live, dan asosiasi bukan efek sebab-akibat.",
      modelNoteReal: " (data uji terpisah, data starter asli).",
      modelNoteSynthetic: " (hanya cek pipeline data sintetis).",
      dataWarnSynthetic: "⚠️ Model versi ini dilatih dengan data sintetis berlabel jelas karena dataset asli tidak terpasang. Metrik di bawah membuktikan pipeline-nya jalan, bukan performa nyata.",
    },
  };

  var lang = (navigator.language || "en").toLowerCase().indexOf("id") === 0
    ? "id" : "en";
  function t() { return STRINGS[lang]; }
  var $ = function (id) { return document.getElementById(id); };
  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;",
               "'": "&#39;" }[c];
    });
  }
  function pct1(x) { return (Math.round(x * 1000) / 10).toFixed(1); }
  function pct0(x) { return String(Math.round(x * 100)); }

  var queue = [], current = null, chosenPkg = "days30";
  // The queue button only accepts the pet currently shown in step 2, and
  // only while the form still matches that assessment. Any form edit
  // after assessing disables it again until the user re-assesses, so a
  // stale result can never be queued by mistake.
  var assessedFresh = false, assessedOnce = false;
  function updateAddQueue() {
    $("add-queue").disabled = !assessedFresh;
    $("add-queue-hint").textContent = assessedFresh ? ""
      : assessedOnce ? t().addqueuehintStale : t().addqueuehintFirst;
  }

  function assess(pet, isSample) {
    var risk = predictRisk(pet, model);
    var bin = riskInterval(risk, model);
    // Cost range uses the Wilson interval widened to include the point
    // estimate, so the range always contains the headline total.
    var need = estimateNeed(pet, risk, model, bin
      ? [Math.min(bin.wilson95[0], risk), Math.max(bin.wilson95[1], risk)]
      : null);
    return { name: pet.name || t().unnamed, pet: pet, risk: risk,
             bin: bin, need: need, sample: !!isSample };
  }

  function pkgLabel(pk) {
    if (pk.key === "full") return t().full(pk.days);
    return t()[pk.key];
  }

  function renderResult() {
    if (!current) return;
    var a = current, s = t();
    var band = a.risk >= 0.6 ? s.bandHigh
      : a.risk >= 0.4 ? s.bandMed : s.bandLow;
    var contrib = contributions(a.pet, model);
    var up = contrib.filter(function (c) { return c.value > 0.01; }).slice(0, 3);
    var down = contrib.filter(function (c) { return c.value < -0.01; }).slice(0, 3);
    function factorList(rows, arrow) {
      return rows.map(function (c) {
        var label = model.feature_labels[c.feature][lang];
        return "<li>" + arrow + " " + esc(label) + " (" +
          (c.value > 0 ? "+" : "") + c.value.toFixed(2) + ")</li>";
      }).join("");
    }
    var bd = a.need.breakdown;
    var rows = "<tr><td>" + s.dailyCare + "</td><td>" +
      s.dailyCalc(formatRM(bd.baseSen), bd.sizeMult,
                  bd.healthSen ? formatRM(bd.healthSen) : null,
                  bd.quantity) +
      "</td><td class='num'>" + formatRM(a.need.dailySen) + "</td></tr>" +
      "<tr><td>" + s.stay(a.need.expectedDays) + "</td><td>" +
      s.stayCalc(formatRM(a.need.dailySen), a.need.expectedDays) +
      "</td><td class='num'>" + formatRM(a.need.staySen) + "</td></tr>" +
      a.need.oneOff.map(function (i) {
        return "<tr><td>" + s[i.key] + "</td><td>—</td>" +
          "<td class='num'>" + formatRM(i.sen) + "</td></tr>";
      }).join("") +
      "<tr><th>" + s.total + "</th><th></th><th class='num'>" +
      formatRM(a.need.totalSen) + "</th></tr>";

    $("result").innerHTML =
      "<p class='risk-head' tabindex='-1' id='result-head'>" +
      esc(s.riskOf(a.name)) + " <span class='band'>" + band + "</span></p>" +
      "<div class='bar' role='meter' aria-valuemin='0' aria-valuemax='100' " +
      "aria-valuenow='" + Math.round(a.risk * 100) + "' aria-label='" +
      esc(band) + " " + pct1(a.risk) + "%'><i style='width:" +
      Math.round(a.risk * 100) + "%'></i></div>" +
      "<p>" + (a.bin
        ? s.interval(pct1(a.risk), pct0(a.bin.wilson95[0]),
                     pct0(a.bin.wilson95[1]), pct0(a.bin.observed_rate),
                     a.bin.n)
        : pct1(a.risk) + "%") + "</p>" +
      (up.length ? "<h3>" + s.factorsUp + "</h3><ul>" +
        factorList(up, "↑") + "</ul>" : "") +
      (down.length ? "<h3>" + s.factorsDown + "</h3><ul>" +
        factorList(down, "↓") + "</ul>" : "") +
      "<table><caption>" + s.costTitle + "</caption><thead><tr><th>" +
      s.colItem + "</th><th>" + s.colCalc + "</th><th class='num'>" +
      s.colAmt + "</th></tr></thead><tbody>" + rows + "</tbody></table>" +
      (a.need.daysLow != null ? "<p>" + s.stayRange(a.need.daysLow,
        a.need.daysHigh, formatRM(a.need.totalLowSen),
        formatRM(a.need.totalHighSen)) + "</p>" : "") +
      "<p class='hint'>" + s.assumptions + "</p>";
    renderPackages();
  }

  function renderPackages() {
    if (!current) { $("packages").innerHTML = ""; return; }
    var s = t(), pkgs = sponsorPackages(current.need);
    if (!pkgs.some(function (p) { return p.key === chosenPkg; })) {
      chosenPkg = "days30";
    }
    $("packages").innerHTML =
      "<fieldset><legend>" + s.pkgLegend + "</legend>" +
      pkgs.map(function (pk) {
        return "<label class='pkg'><input type='radio' name='pkg' value='" +
          pk.key + "'" + (pk.key === chosenPkg ? " checked" : "") + "> " +
          "<span>" + esc(pkgLabel(pk)) + "</span>" +
          "<span class='amt'>" + formatRM(pk.sen) + "</span></label>";
      }).join("") +
      "<p aria-live='polite' id='pkg-chosen'></p></fieldset>";
    Array.prototype.forEach.call(
      document.querySelectorAll("input[name='pkg']"), function (r) {
        r.addEventListener("change", function () {
          chosenPkg = r.value; renderPkgChosen();
        });
      });
    renderPkgChosen();
  }

  function renderPkgChosen() {
    var el = $("pkg-chosen");
    if (!el || !current) return;
    var pk = sponsorPackages(current.need)
      .filter(function (p) { return p.key === chosenPkg; })[0];
    el.innerHTML = t().pkgChosen(esc(pkgLabel(pk)), formatRM(pk.sen),
                                  esc(current.name));
  }

  function renderQueue() {
    var s = t();
    var budgetSen = parseMoneySen($("budget-num").value);
    var err = $("e-budget");
    if (budgetSen === null || budgetSen > 10000000) {
      err.textContent = s.errBudget; err.hidden = false;
      $("budget-num").setAttribute("aria-invalid", "true");
      return;
    }
    err.hidden = true;
    $("budget-num").removeAttribute("aria-invalid");
    if (!queue.length) {
      $("queue").innerHTML = "<p>" + s.queueEmpty + "</p>";
      return;
    }
    var alloc = allocateBudget(queue, budgetSen);
    var byName = {};
    alloc.plan.forEach(function (p) { byName[p.name] = p; });
    var ordered = queue.slice().sort(function (a, b) {
      return b.risk - a.risk;
    });
    $("queue").innerHTML = "<ul class='queue'>" + ordered.map(function (a) {
      var got = byName[a.name];
      var idx = queue.indexOf(a);
      return "<li><div class='row'><span><b>" + esc(a.name) + "</b> " +
        (a.sample ? "<span class='sample-tag'>" + s.sample + "</span>" : "") +
        "<br>" + s.needLine(pct1(a.risk), formatRM(a.need.totalSen)) +
        (got ? "<br>" + s.allocated(formatRM(got.sen), got.coversPct,
                                     got.daysCovered) : "") +
        "</span><button type='button' class='small' data-remove='" + idx +
        "'>" + s.remove + "</button></div></li>";
    }).join("") + "</ul><p>" + s.budgetSummary(
      formatRM(alloc.allocatedSen), formatRM(alloc.unspentSen),
      formatRM(budgetSen)) + "</p>";
    Array.prototype.forEach.call(
      document.querySelectorAll("[data-remove]"), function (btn) {
        btn.addEventListener("click", function () {
          queue.splice(+btn.getAttribute("data-remove"), 1);
          renderQueue();
        });
      });
  }

  function renderMethod() {
    var s = t(), m = model.metrics;
    var calRows = (model.calibration_bins || []).map(function (b) {
      return "<tr><td>" + pct0(b.p_min) + "–" + pct0(b.p_max) +
        "%</td><td class='num'>" + b.n + "</td><td class='num'>" +
        pct1(b.mean_predicted) + "%</td><td class='num'>" +
        pct1(b.observed_rate) + "%</td><td class='num'>" +
        pct0(b.wilson95[0]) + "–" + pct0(b.wilson95[1]) + "%</td></tr>";
    }).join("");
    var seg = m.segment_metrics_test || {};
    function segLine(key, label) {
      return seg[key] ? "<li>" + label + ": AUC " + seg[key].auc +
        ", n=" + seg[key].n + "</li>" : "";
    }
    $("method-body").innerHTML =
      "<p>" + (model.is_synthetic ? s.dataWarnSynthetic : s.dataWarnReal) + "</p>" +
      "<p>Logistic regression (" + model.features.length + " features) + Platt calibration " +
      "(a=" + model.calibration.a + ", b=" + model.calibration.b +
      "), fitted on a held-out calibration slice. Test set n=" +
      m.model_test_calibrated.n + ": AUC <b>" +
      m.model_test_calibrated.auc + "</b>, log loss " +
      m.model_test_calibrated.log_loss + ", Brier " +
      m.model_test_calibrated.brier + " vs prevalence baseline AUC " +
      m.baseline_prevalence_test.auc + ", log loss " +
      m.baseline_prevalence_test.log_loss + ", Brier " +
      m.baseline_prevalence_test.brier + ". Leakage checks: no " +
      "forbidden/ID columns as features, zero split overlap, scaler and " +
      "calibration fitted on training partitions only." +
      (m.grouped_rescuer_validation
        ? " Grouped-by-rescuer holdout (no rescuer on both sides): AUC " +
          m.grouped_rescuer_validation.model_grouped_test_calibrated.auc +
          ", n=" + m.grouped_rescuer_validation.test_n + "."
        : "") + "</p>" +
      "<ul>" + segLine("cat", "Cat") + segLine("dog", "Dog") +
      segLine("age_lt_6m", "Age &lt;6m") + segLine("age_6_24m", "Age 6–24m") +
      segLine("age_gt_24m", "Age &gt;24m") + "</ul>" +
      "<table><caption>Calibration (test quintiles)</caption><thead><tr>" +
      "<th>Predicted range</th><th class='num'>n</th>" +
      "<th class='num'>Mean predicted</th><th class='num'>Observed</th>" +
      "<th class='num'>Wilson 95%</th></tr></thead><tbody>" + calRows +
      "</tbody></table>" +
      "<p>Money: integer sen everywhere; daily cost rounded half-up once; " +
      "packages are daily × days exactly; budget allocation is " +
      "highest-risk-first and allocated + unspent always equals the " +
      "budget to the sen. Inference is client-side arithmetic: marginal " +
      "cost RM 0, no server, no paid API. Data source: " +
      esc(model.data_source) + ".</p>";
    $("model-note").textContent =
      "Sponsor-a-Stay v" + model.version + " · " + model.data_source +
      " · test AUC " + m.model_test_calibrated.auc +
      (model.is_synthetic ? s.modelNoteSynthetic : s.modelNoteReal);
  }

  function applyLanguage() {
    document.documentElement.lang = lang === "id" ? "id" : "en";
    $("lang-en").setAttribute("aria-pressed", lang === "en" ? "true" : "false");
    $("lang-id").setAttribute("aria-pressed", lang === "id" ? "true" : "false");
    Array.prototype.forEach.call(
      document.querySelectorAll("[data-i18n]"), function (el) {
        var v = t()[el.getAttribute("data-i18n")];
        if (typeof v === "string") el.textContent = v;
      });
    $("badge").textContent =
      model.is_synthetic ? t().badgeSynthetic : t().badgeReal;
    document.title = t().title;
    $("meta-desc").setAttribute("content", t().metaDesc);
    $("lang-group").setAttribute("aria-label", t().langGroup);
    Array.prototype.forEach.call(
      document.querySelectorAll("[data-i18n-placeholder]"), function (el) {
        el.placeholder = t()[el.getAttribute("data-i18n-placeholder")];
      });
    // Translate the sample description only while it is still the
    // untouched default in either language; never overwrite user text.
    if ($("f-desc").value === STRINGS.en.descDefault ||
        $("f-desc").value === STRINGS.id.descDefault) {
      $("f-desc").value = t().descDefault;
    }
    updateAddQueue();
    updateSliderText();
    // Sample names keep their (sample) tag via the queue renderer.
    if (current) renderResult();
    renderQueue();
    renderMethod();
  }

  function readRaw() {
    return { name: $("f-name").value, type: $("f-type").value,
      age: $("f-age").value, gender: $("f-gender").value,
      size: $("f-size").value, fur: $("f-fur").value,
      vaccinated: $("f-vaccinated").value, dewormed: $("f-dewormed").value,
      sterilized: $("f-sterilized").value, health: $("f-health").value,
      quantity: $("f-quantity").value, fee: $("f-fee").value,
      video: $("f-video").value, photo: $("f-photo").value,
      colors: $("f-colors").value, desc: $("f-desc").value };
  }

  var RANGES = { age: [0, 240], photo: [0, 30], quantity: [1, 10],
                 video: [0, 5], colors: [1, 3], fee: [0, 100000] };
  function showErrors(errors) {
    var s = t(), first = null;
    ["name", "age", "photo", "quantity", "fee", "video", "colors"]
      .forEach(function (f) {
        var errEl = $("e-" + f), input = $("f-" + f);
        if (!errEl || !input) return;
        if (errors[f]) {
          errEl.textContent =
            errors[f] === "required" ? s.errRequired :
            errors[f] === "integer" ? s.errInteger :
            errors[f] === "money" ? s.errMoney :
            errors[f] === "toolong" ? s.errToolong :
            s.errRange(RANGES[f][0], RANGES[f][1]);
          errEl.hidden = false;
          input.setAttribute("aria-invalid", "true");
          if (!first) first = input;
        } else {
          errEl.hidden = true;
          input.removeAttribute("aria-invalid");
        }
      });
    if (first) {
      if (["quantity", "fee", "video", "colors"].indexOf(
            first.id.slice(2)) >= 0) $("more-fields").open = true;
      first.focus();
    }
    return first;
  }

  $("pet-form").addEventListener("submit", function (ev) {
    ev.preventDefault();
    var res = validatePet(readRaw());
    if (!res.ok) { showErrors(res.errors); return; }
    showErrors({});
    current = assess(res.pet, false);
    assessedFresh = true; assessedOnce = true; updateAddQueue();
    renderResult();
    var head = $("result-head");
    if (head) head.focus();
  });

  $("pet-form").addEventListener("input", function () {
    if (assessedFresh) { assessedFresh = false; updateAddQueue(); }
  });
  $("add-queue").addEventListener("click", function () {
    if (!current || !assessedFresh) return;
    queue.push(current);
    renderQueue();
    $("step3-h").setAttribute("tabindex", "-1");
    $("step3-h").focus();
  });

  function updateSliderText() {
    // Screen readers announce the slider's own value; amounts typed
    // above RM 1,000 live in the number field (see the hint text).
    $("budget-range").setAttribute("aria-valuetext",
      formatRM(Math.round(+$("budget-range").value * 100)));
  }
  $("budget-num").addEventListener("input", function () {
    var sen = parseMoneySen($("budget-num").value);
    if (sen !== null) $("budget-range").value = Math.min(1000, sen / 100);
    updateSliderText();
    renderQueue();
  });
  $("budget-range").addEventListener("input", function () {
    $("budget-num").value = $("budget-range").value;
    updateSliderText();
    renderQueue();
  });
  $("lang-en").addEventListener("click", function () {
    lang = "en"; applyLanguage();
  });
  $("lang-id").addEventListener("click", function () {
    lang = "id"; applyLanguage();
  });

  var samples = [
    { name: "Milo", type: "dog", ageMonths: 48, gender: "male",
      maturitySize: 3, furLength: 1, vaccinated: "not-sure",
      dewormed: "not-sure", sterilized: "no", health: 2, quantity: 1,
      fee: 0, videoAmt: 0, photoAmt: 2, descriptionLen: 120, colorCount: 2 },
    { name: "Sasa", type: "cat", ageMonths: 12, gender: "female",
      maturitySize: 1, furLength: 2, vaccinated: "yes", dewormed: "yes",
      sterilized: "yes", health: 1, quantity: 1, fee: 50, videoAmt: 1,
      photoAmt: 6, descriptionLen: 420, colorCount: 1 },
    { name: "Bruno", type: "dog", ageMonths: 108, gender: "male",
      maturitySize: 2, furLength: 1, vaccinated: "yes", dewormed: "yes",
      sterilized: "yes", health: 3, quantity: 1, fee: 0, videoAmt: 0,
      photoAmt: 1, descriptionLen: 60, colorCount: 1 },
  ];
  samples.forEach(function (p) { queue.push(assess(p, true)); });
  current = queue[0];
  applyLanguage();
})(typeof window !== "undefined" ? window : globalThis);
