// Sponsor-a-Stay v4 demo logic (real starter-data model).
// Detailed and precise, but simple: 3 steps, plain language, honest
// uncertainty, money in whole sen. Pure functions first (unit-testable in
// Node, mirrored in train_model.py), DOM wiring at the bottom.
// No network, no paid APIs, works offline from file://.
(function (root) {
  "use strict";

  // ---------------------------------------------------------- pure core --
  function roundHalfUp(x) { return Math.floor(x + 0.5); }

  // Mirror of breed_state_features() in train_model.py. Unknown
  // breed/state map to training-population fractions exported in the
  // model, so the optional fields are neutral when left alone.
  var STATE_CODES = { kl: 41401, selangor: 41326, penang: 41327,
                      johor: 41336, perak: 41330 };
  function breedStateFeatures(p, model) {
    var d = (model && model.unknown_defaults) || {};
    var bg = p.breedGroup || "unknown", isDog = p.type === "dog";
    var mixedDog, domesticCat, cross;
    if (bg === "mixed" || bg === "domestic") {
      mixedDog = isDog ? 1 : 0; domesticCat = isDog ? 0 : 1; cross = 0;
    } else if (bg === "cross") {
      mixedDog = 0; domesticCat = 0; cross = 1;
    } else if (bg === "pure") {
      mixedDog = 0; domesticCat = 0; cross = 0;
    } else {
      var frac = ((d.breed_unknown || {})[isDog ? "dog" : "cat"]) ||
        (isDog ? { mixed_dog: 0.73, domestic_cat: 0, cross: 0.31 }
               : { mixed_dog: 0, domestic_cat: 0.77, cross: 0.25 });
      mixedDog = frac.mixed_dog; domesticCat = frac.domestic_cat;
      cross = frac.cross;
    }
    var keys = ["kl", "selangor", "penang", "johor", "perak", "other"];
    var stateFeats, st = p.state;
    if (typeof st === "number" && st > 0) {
      stateFeats = keys.slice(0, 5).map(function (k) {
        return STATE_CODES[k] === st ? 1 : 0;
      });
      stateFeats.push(keys.slice(0, 5).some(function (k) {
        return STATE_CODES[k] === st;
      }) ? 0 : 1);
    } else {
      var sf = d.state_unknown ||
        { kl: 0.26, selangor: 0.58, penang: 0.06, johor: 0.03,
          perak: 0.03, other: 0.04 };
      stateFeats = keys.map(function (k) { return sf[k]; });
    }
    return [mixedDog, domesticCat, cross].concat(stateFeats);
  }

  // Mirror of featurise_pet() in train_model.py - keep the two in sync.
  function featurise(p, model) {
    var ageLog = Math.log1p(Math.max(0, p.ageMonths));
    var feeLog = Math.log1p(Math.max(0, p.fee || 0));
    var descLog = Math.log1p(Math.max(0, p.descriptionLen || 0));
    var photo = Math.min(15, Math.max(0, p.photoAmt || 0));
    var isDog = p.type === "dog" ? 1 : 0;
    var qtyLog = Math.log1p(Math.min(10, Math.max(1, p.quantity || 1)));
    var base = [
      isDog,
      ageLog,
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
      feeLog,
      Math.min(5, Math.max(0, p.videoAmt || 0)),
      photo,
      descLog,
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
      isDog * ageLog,
      qtyLog,
      p.health === 2 ? 1 : 0,
      p.health === 3 ? 1 : 0,
      p.maturitySize === 1 ? 1 : 0,
      (p.maturitySize || 2) >= 3 ? 1 : 0,
      descLog * descLog,
      (p.photoAmt || 0) >= 6 ? 1 : 0,
    ];
    var inter = [
      ageLog * ageLog,
      p.ageMonths >= 3 && p.ageMonths <= 12 ? 1 : 0,
      p.ageMonths > 12 && p.ageMonths <= 36 ? 1 : 0,
      feeLog * ageLog,
      photo * descLog,
      isDog * (p.maturitySize || 2),
      (1 - isDog) * (p.furLength || 1),
      (p.sterilized === "yes" ? 1 : 0) * ageLog,
      qtyLog * ageLog,
      photo * photo / 10,
      (p.fee || 0) > 100 ? 1 : 0,
      (p.fee || 0) > 0 && (p.fee || 0) <= 100 ? 1 : 0,
      p.vaccinated === "yes" && p.dewormed === "yes" &&
        p.sterilized === "yes" ? 1 : 0,
      p.vaccinated !== "yes" && p.dewormed !== "yes" &&
        p.sterilized !== "yes" ? 1 : 0,
      (p.videoAmt || 0) > 0 ? 1 : 0,
      p.furLength === 3 ? 1 : 0,
      p.maturitySize === 4 ? 1 : 0,
    ];
    return base.concat(breedStateFeatures(p, model), inter);
  }

  function sigmoid(z) {
    z = Math.max(-35, Math.min(35, z));
    return 1 / (1 + Math.exp(-z));
  }

  function treeValue(tree, x) {
    var node = tree;
    while (node.length > 1) {
      node = x[node[0]] <= node[1] ? node[2] : node[3];
    }
    return node[0];
  }

  // Ensemble risk: 0.4 x logistic + 0.6 x LightGBM (500 shallow trees
  // exported as compact nested arrays). No post-hoc calibration: it
  // made grouped-CV calibration worse (see train_model.py).
  function predictRisk(p, model) {
    var x = featurise(p, model), z = model.bias;
    for (var i = 0; i < x.length; i++) {
      z += model.weights[i] * (x[i] - model.mean[i]) / model.scale[i];
    }
    var raw = 0, trees = model.trees || [];
    for (var t = 0; t < trees.length; t++) raw += treeValue(trees[t], x);
    var w = model.blend_weights || { logistic: 0.4, gbm: 0.6 };
    return w.logistic * sigmoid(z) + w.gbm * sigmoid(raw);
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

  // Per-feature push on the logistic component's logit (the readable
  // half of the ensemble): positive raises risk, negative lowers.
  function contributions(p, model) {
    var x = featurise(p, model);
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
    var f = (model && model.days_formula) || { base: 12, span: 82 };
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

  // Unique id per queue item: names are NOT identity (two pets can share
  // a name, or both be unnamed), so allocation/render/remove key on id.
  var idCounter = 0;
  function makeId() {
    idCounter += 1;
    return "pet-" + Date.now().toString(36) + "-" + idCounter + "-" +
      Math.floor(Math.random() * 1e9).toString(36);
  }

  // Highest risk first; name, then id, break ties. Invariant, to the sen:
  // sum(plan.sen) + unspentSen === budgetSen. No dust threshold: even a
  // RM 5 budget is allocated in full (partial funding is shown as such).
  function allocateBudget(queue, budgetSen) {
    var sorted = queue.slice().sort(function (a, b) {
      if (b.risk !== a.risk) return b.risk - a.risk;
      if (a.name !== b.name) return a.name < b.name ? -1 : 1;
      return String(a.id) < String(b.id) ? -1 : 1;
    });
    var left = Math.max(0, Math.floor(budgetSen)), plan = [];
    sorted.forEach(function (item) {
      if (left <= 0) return;
      var give = Math.min(left, item.need.totalSen);
      if (give > 0) {
        plan.push({ id: item.id, name: item.name, risk: item.risk, sen: give,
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

  // Parse "150", "150.5", "150,55" -> sen (dot or comma decimal
  // separator, matching EN/ID display). Anything else -> null, so the
  // UI can show a specific error instead of silently rounding money.
  function parseMoneySen(text) {
    if (typeof text !== "string") return null;
    var m = /^\s*(\d+)(?:[.,](\d{1,2}))?\s*$/.exec(text);
    if (!m) return null;
    return parseInt(m[1], 10) * 100 +
      (m[2] ? parseInt((m[2] + "0").slice(0, 2), 10) : 0);
  }

  // Locale number display: EN 1,234.56 / ID 1.234,56. Display only;
  // money stays integer sen underneath, so invariants are untouched.
  function groupInt(digits, langCode) {
    return String(digits).replace(/\B(?=(\d{3})+(?!\d))/g,
                                   langCode === "id" ? "." : ",");
  }
  function formatInt(value, langCode) {
    var sign = value < 0 ? "-" : "";
    return sign + groupInt(Math.abs(Math.round(value)), langCode);
  }
  function formatDecimal(value, langCode, digits) {
    var fixed = Number(value).toFixed(digits);
    var parts = fixed.split(".");
    var out = (parts[0].charAt(0) === "-" ? "-" : "") +
      groupInt(parts[0].replace("-", ""), langCode);
    if (digits > 0) {
      out += (langCode === "id" ? "," : ".") + parts[1];
    }
    return out;
  }
  function formatTrim(value, langCode, digits) {
    var out = formatDecimal(value, langCode, digits);
    var sep = langCode === "id" ? "," : ".";
    if (out.indexOf(sep) >= 0) {
      out = out.replace(/0+$/, "").replace(/[.,]$/, "");
    }
    return out;
  }
  function formatRM(sen, langCode) {
    var sign = sen < 0 ? "-" : "";
    var abs = Math.abs(Math.round(sen));
    var ringgit = groupInt(Math.floor(abs / 100), langCode);
    var cents = String(abs % 100);
    if (cents.length < 2) cents = "0" + cents;
    return sign + "RM " + ringgit +
      (langCode === "id" ? "," : ".") + cents;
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
      breedGroup: ["mixed", "domestic", "cross", "pure"].indexOf(
        raw.breedGroup) >= 0 ? raw.breedGroup : "unknown",
      state: /^\d+$/.test(String(raw.state || ""))
        ? parseInt(raw.state, 10) : "unknown",
    } };
  }

  // ------------------------------------------- platform (simulation) --
  // Everything below is a TRANSPARENT SIMULATION layer around the real
  // model: sample shelters/pets, simulated donations recorded only on
  // this device, no real money ever moves. Risk figures are computed
  // by the same v4 model from each sample pet's attributes, and targets
  // come from the same shelter cost tables the shelter dashboard edits.
  var CURRENCIES = {
    MYR: { symbol: "RM ", decimals: 2 },
    IDR: { symbol: "Rp ", decimals: 0 },
    SGD: { symbol: "S$ ", decimals: 2 },
    USD: { symbol: "US$ ", decimals: 2 },
  };
  // Default shelter cost tables per country, in minor units (sen for
  // MYR/SGD/USD, whole rupiah for IDR). These are planning assumptions
  // a shelter replaces with its own actual prices -- NOT currency
  // conversions of one table. MYR matches the analysis cost table
  // (daily base cat RM6 / dog RM9 split food + other care).
  var DEFAULT_COST_TABLES = {
    MYR: { dailyFood: { cat: 420, dog: 600 },
           dailyOther: { cat: 180, dog: 300 },
           medicineDaily: { "1": 0, "2": 400, "3": 1200 },
           vaccine: 8000, deworm: 3000,
           sterilize: { cat: 15000, dog: 25000 } },
    IDR: { dailyFood: { cat: 12000, dog: 17000 },
           dailyOther: { cat: 6000, dog: 8000 },
           medicineDaily: { "1": 0, "2": 15000, "3": 40000 },
           vaccine: 150000, deworm: 50000,
           sterilize: { cat: 400000, dog: 700000 } },
    SGD: { dailyFood: { cat: 300, dog: 450 },
           dailyOther: { cat: 150, dog: 200 },
           medicineDaily: { "1": 0, "2": 300, "3": 900 },
           vaccine: 6000, deworm: 2500,
           sterilize: { cat: 15000, dog: 25000 } },
    USD: { dailyFood: { cat: 220, dog: 330 },
           dailyOther: { cat: 110, dog: 170 },
           medicineDaily: { "1": 0, "2": 250, "3": 800 },
           vaccine: 4500, deworm: 1800,
           sterilize: { cat: 11000, dog: 18000 } },
  };
  var SIZE_MULT = { "1": 0.8, "2": 1.0, "3": 1.35, "4": 1.7 };

  function formatMoney(minor, currency, langCode) {
    var c = CURRENCIES[currency] || CURRENCIES.MYR;
    var sign = minor < 0 ? "-" : "";
    var abs = Math.abs(Math.round(minor));
    var pow = Math.pow(10, c.decimals);
    var whole = groupInt(Math.floor(abs / pow), langCode);
    if (!c.decimals) return sign + c.symbol + whole;
    var frac = String(abs % pow);
    while (frac.length < c.decimals) frac = "0" + frac;
    return sign + c.symbol + whole +
      (langCode === "id" ? "," : ".") + frac;
  }
  // Parse a typed major-unit amount into minor units for a currency.
  function parseMoneyMinor(text, currency) {
    var c = CURRENCIES[currency] || CURRENCIES.MYR;
    if (typeof text !== "string") return null;
    var m = /^\s*(\d+)(?:[.,](\d{1,2}))?\s*$/.exec(text);
    if (!m) return null;
    if (!c.decimals) return m[2] ? null : parseInt(m[1], 10);
    return parseInt(m[1], 10) * 100 +
      (m[2] ? parseInt((m[2] + "0").slice(0, 2), 10) : 0);
  }

  // Itemised funding target from a shelter cost table. Categories:
  // food, medicine, vaccine, deworm, sterilize, other. Sum of the
  // categories always equals totalMinor (integer minor units).
  function estimateNeedTable(p, risk, table, model) {
    var days = expectedDays(risk, model);
    var mult = SIZE_MULT[String(p.maturitySize || 2)] || 1;
    var qty = p.quantity || 1;
    var foodDaily = roundHalfUp(table.dailyFood[p.type] * mult * qty);
    var otherDaily = roundHalfUp(table.dailyOther[p.type] * mult * qty);
    var medDaily = roundHalfUp(
      (table.medicineDaily[String(p.health || 1)] || 0) * qty);
    var cats = {
      food: foodDaily * days,
      medicine: medDaily * days,
      vaccine: p.vaccinated !== "yes" ? table.vaccine : 0,
      deworm: p.dewormed !== "yes" ? table.deworm : 0,
      sterilize: p.sterilized !== "yes" ? table.sterilize[p.type] : 0,
      other: otherDaily * days,
    };
    var total = Object.keys(cats).reduce(function (s, k) {
      return s + cats[k];
    }, 0);
    return { days: days, categories: cats, totalMinor: total,
             dailyMinor: foodDaily + otherDaily + medDaily };
  }

  // AI Rescue Priority. Simulation on the real starter data showed
  // risk-only ordering is near-optimal for targeting accuracy, so risk
  // stays the default everywhere; this score is an opt-in mode that
  // trades a little targeting accuracy for urgency and funding-gap
  // fairness. All three components are shown to the donor.
  function priorityScore(item) {
    var risk = Math.min(1, Math.max(0, item.risk || 0));
    var urgency = Math.min(1, Math.max(0, (item.daysWaiting || 0) / 90));
    if (item.pet && item.pet.health === 3) {
      urgency = Math.min(1, urgency + 0.25);
    }
    var target = item.targetMinor != null ? item.targetMinor
      : (item.need ? item.need.totalSen : 0);
    var raised = item.raisedMinor || 0;
    var gap = target > 0
      ? Math.min(1, Math.max(0, 1 - raised / target)) : 0;
    return { score: 0.8 * risk + 0.1 * urgency + 0.1 * gap,
             risk: risk, urgency: urgency, gap: gap };
  }
  // mode: "risk" (default) | "priority" | "waiting".
  function rankPets(items, mode) {
    function key(it) {
      if (mode === "priority") return priorityScore(it).score;
      if (mode === "waiting") return it.daysWaiting || 0;
      return it.risk || 0;
    }
    return items.slice().sort(function (a, b) {
      var d = key(b) - key(a);
      if (d !== 0) return d;
      if ((b.daysWaiting || 0) !== (a.daysWaiting || 0)) {
        return (b.daysWaiting || 0) - (a.daysWaiting || 0);
      }
      return String(a.id) < String(b.id) ? -1 : 1;
    });
  }
  // Budget allocation in any ranking mode; same integer invariant as
  // allocateBudget (allocated + unspent === budget). Items may carry
  // need.totalSen (analysis queue) or targetMinor/raisedMinor
  // (platform pets: allocation caps at the unfunded remainder).
  function allocateBudgetMode(items, budgetMinor, mode) {
    var left = Math.max(0, Math.floor(budgetMinor)), plan = [];
    rankPets(items, mode || "risk").forEach(function (item) {
      if (left <= 0) return;
      var cap = item.targetMinor != null
        ? Math.max(0, item.targetMinor - (item.raisedMinor || 0))
        : item.need.totalSen;
      var give = Math.min(left, cap);
      if (give > 0) {
        plan.push({ id: item.id, name: item.name, risk: item.risk,
                    minor: give, sen: give,
                    priority: priorityScore(item) });
        left -= give;
      }
    });
    return { plan: plan, allocatedMinor: budgetMinor - left,
             allocatedSen: budgetMinor - left,
             unspentMinor: left, unspentSen: left };
  }

  // Sample shelters and pets. Fictional, labelled as samples in the UI.
  // Attributes feed the real model; daysWaiting and seedRaisedPct are
  // stated simulation inputs, not measurements.
  var SAMPLE_SHELTERS = [
    { id: "sh-harapan", name: "Rumah Harapan Rescue (sample)",
      city: "Selangor, Malaysia", currency: "MYR", verified: true,
      story: { en: "A small volunteer shelter caring for about 60 cats and dogs, mostly local mixed breeds rescued from the street.",
               id: "Shelter relawan kecil yang merawat sekitar 60 kucing dan anjing, kebanyakan ras campuran lokal hasil rescue dari jalanan." } },
    { id: "sh-ceria", name: "Panti Ceria Hewan (contoh)",
      city: "Yogyakarta, Indonesia", currency: "IDR", verified: true,
      story: { en: "A community shelter that takes in injured strays and runs a weekly sterilisation clinic with local vets.",
               id: "Shelter komunitas yang menampung hewan jalanan terluka dan mengadakan klinik sterilisasi mingguan bersama dokter hewan setempat." } },
    { id: "sh-harbour", name: "Harbour Paws Society (sample)",
      city: "Singapore", currency: "SGD", verified: false,
      story: { en: "A foster-based rescue network. Verification documents are still being reviewed in this simulation.",
               id: "Jaringan rescue berbasis foster. Dokumen verifikasinya masih ditinjau dalam simulasi ini." } },
  ];
  function samplePet(id, shelterId, name, type, ageMonths, gender, size,
                     health, vaccinated, dewormed, sterilized, photoAmt,
                     descLen, breedGroup, state, daysWaiting,
                     seedRaisedPct, color, storyEn, storyId) {
    return { id: id, shelterId: shelterId, sample: true,
      daysWaiting: daysWaiting, seedRaisedPct: seedRaisedPct,
      color: color, story: { en: storyEn, id: storyId },
      pet: { name: name, hasName: true, type: type,
        ageMonths: ageMonths, gender: gender, maturitySize: size,
        furLength: 1, vaccinated: vaccinated, dewormed: dewormed,
        sterilized: sterilized, health: health, quantity: 1, fee: 0,
        videoAmt: 0, photoAmt: photoAmt, descriptionLen: descLen,
        colorCount: 2, breedGroup: breedGroup, state: state } };
  }
  var SAMPLE_PETS = [
    samplePet("pet-milo", "sh-harapan", "Milo", "dog", 48, "male", 3, 2,
      "not-sure", "not-sure", "no", 2, 120, "mixed", 41326, 67, 30,
      "#c97b3f",
      "Milo was found near a market, thin and wary. He now greets volunteers at the gate, but adult mixed-breed dogs like him are passed over again and again.",
      "Milo ditemukan di dekat pasar, kurus dan waspada. Sekarang ia menyambut relawan di gerbang, tapi anjing dewasa campuran seperti dia terus dilewati calon adopter."),
    samplePet("pet-sasa", "sh-harapan", "Sasa", "cat", 12, "female", 1, 1,
      "yes", "yes", "yes", 6, 420, "domestic", 41401, 9, 55,
      "#8a8f98",
      "Sasa is a gentle domestic cat, litter trained and playful. Healthy young cats usually find homes fast; her sponsorship mainly covers the short wait.",
      "Sasa kucing domestik yang lembut, terlatih, dan suka bermain. Kucing muda sehat biasanya cepat dapat rumah; sponsornya terutama menutup masa tunggu yang singkat."),
    samplePet("pet-bruno", "sh-harapan", "Bruno", "dog", 108, "male", 2, 3,
      "yes", "yes", "yes", 1, 60, "mixed", 41327, 121, 18,
      "#5d4630",
      "Bruno is a senior dog with a serious skin condition that needs daily medicine. Seniors wait longest, and his care costs more every day.",
      "Bruno anjing senior dengan masalah kulit serius yang butuh obat harian. Hewan senior paling lama menunggu, dan biaya perawatannya lebih besar setiap hari."),
    samplePet("pet-luna-cat", "sh-harapan", "Luna", "cat", 3, "female", 1, 1,
      "no", "no", "no", 3, 90, "domestic", 41326, 21, 12,
      "#3f3a36",
      "Luna is a three-month-old kitten, not yet vaccinated or sterilised. Kittens are many; the ones without good photos wait.",
      "Luna anak kucing tiga bulan, belum divaksin dan belum steril. Anak kucing jumlahnya banyak; yang fotonya kurang bagus jadi menunggu."),
    samplePet("pet-kira", "sh-harapan", "Kira", "dog", 18, "female", 3, 1,
      "yes", "yes", "no", 4, 200, "cross", 41336, 44, 40,
      "#d9b380",
      "Kira is an energetic young cross-breed who needs sterilisation before adoption. She is friendly but big, and big dogs wait longer.",
      "Kira anjing muda silangan yang energik dan perlu steril sebelum adopsi. Ia ramah tapi besar, dan anjing besar lebih lama menunggu."),
    samplePet("pet-oyen", "sh-ceria", "Oyen", "cat", 30, "male", 2, 2,
      "yes", "yes", "yes", 2, 150, "domestic", "unknown", 58, 35,
      "#e08a2e",
      "Oyen is a ginger street cat recovering from a leg injury. He is affectionate and ready, once his medicine course finishes.",
      "Oyen kucing jalanan oranye yang sedang pulih dari luka kaki. Ia manja dan siap diadopsi setelah pengobatan selesai."),
    samplePet("pet-belang", "sh-ceria", "Belang", "dog", 60, "male", 3, 1,
      "not-sure", "not-sure", "no", 1, 70, "mixed", "unknown", 93, 22,
      "#7a5c40",
      "Belang is a calm five-year-old mixed-breed dog. Adult local dogs are the hardest to place, even the gentle ones.",
      "Belang anjing campuran lima tahun yang tenang. Anjing lokal dewasa paling sulit dicarikan rumah, bahkan yang lembut sekalipun."),
    samplePet("pet-putih", "sh-ceria", "Putih", "cat", 8, "female", 1, 1,
      "yes", "no", "no", 5, 260, "domestic", "unknown", 15, 48,
      "#e8e2d6",
      "Putih is a white young cat who loves people. She still needs deworming and sterilisation before she can go home.",
      "Putih kucing muda putih yang suka manusia. Ia masih perlu obat cacing dan steril sebelum bisa pulang ke rumah baru."),
    samplePet("pet-joko", "sh-ceria", "Joko", "dog", 4, "male", 2, 2,
      "no", "no", "no", 2, 80, "mixed", "unknown", 26, 8,
      "#4c4c4c",
      "Joko is a four-month-old puppy with a minor illness, found alone by a river. Puppies need vaccines before anything else.",
      "Joko anak anjing empat bulan dengan sakit ringan, ditemukan sendirian di tepi sungai. Anak anjing butuh vaksin sebelum yang lain."),
    samplePet("pet-pepper", "sh-harbour", "Pepper", "cat", 84, "female", 2, 2,
      "yes", "yes", "yes", 3, 180, "cross", "unknown", 110, 26,
      "#6b6f76",
      "Pepper is a seven-year-old cat whose owner passed away. Older cats grieve quietly and are adopted slowly.",
      "Pepper kucing tujuh tahun yang pemiliknya meninggal. Kucing tua berduka diam-diam dan lambat diadopsi."),
    samplePet("pet-cocoa", "sh-harbour", "Cocoa", "dog", 24, "female", 2, 1,
      "yes", "yes", "yes", 7, 350, "pure", "unknown", 6, 70,
      "#8a5a33",
      "Cocoa is a young named-breed dog with great photos. Pets like her usually go fast; she is the comparison case.",
      "Cocoa anjing ras bernama muda dengan foto bagus. Hewan seperti dia biasanya cepat pergi; ia contoh pembandingnya."),
    samplePet("pet-mochi", "sh-harbour", "Mochi", "cat", 5, "male", 1, 1,
      "not-sure", "not-sure", "no", 0, 40, "domestic", "unknown", 33, 15,
      "#cbb9a0",
      "Mochi is a shy kitten with no listing photos yet. Listings without photos wait far longer in the data.",
      "Mochi anak kucing pemalu yang belum punya foto listing. Listing tanpa foto jauh lebih lama menunggu menurut data."),
  ];
  // Each shelter owns its cost table, keyed by shelterId:
  // shelterCosts[shelterId] = { currency, table }. Editing one
  // shelter never changes another shelter, even in the same
  // currency. Missing entry = that country's illustrative default.
  function shelterCostEntry(shelter, shelterCosts) {
    var entry = shelterCosts && shelterCosts[shelter.id];
    var currency = (entry && CURRENCIES[entry.currency])
      ? entry.currency : shelter.currency;
    var table = (entry && entry.table) ||
      DEFAULT_COST_TABLES[currency];
    return { currency: currency, table: table,
             isDefault: !(entry && entry.table) };
  }
  // Enrich sample pets with model risk + costed target. Pure given a
  // model; shelterCosts carries per-shelter edited tables by shelterId.
  function computeSamplePets(model, shelterCosts) {
    return SAMPLE_PETS.map(function (sp) {
      var shelter = SAMPLE_SHELTERS.filter(function (s) {
        return s.id === sp.shelterId;
      })[0];
      var entry = shelterCostEntry(shelter, shelterCosts);
      var table = entry.table;
      var risk = predictRisk(sp.pet, model);
      var need = estimateNeedTable(sp.pet, risk, table, model);
      var seedRaised = Math.round(need.totalMinor * sp.seedRaisedPct / 100);
      return { id: sp.id, shelterId: sp.shelterId, sample: true,
        name: sp.pet.name, pet: sp.pet, story: sp.story,
        color: sp.color, daysWaiting: sp.daysWaiting,
        currency: entry.currency, risk: risk, need: need,
        targetMinor: need.totalMinor, seedRaisedMinor: seedRaised,
        raisedMinor: seedRaised };
    });
  }

  // Share-to-sponsor links: ?pet=<id>&ref=<source>. Ref is sanitised;
  // engagement is tracked separately and never counted as funds.
  function sanitizeRef(ref) {
    ref = String(ref || "").toLowerCase().replace(/[^a-z0-9-]/g, "")
      .slice(0, 32);
    return ref || "direct";
  }
  function buildShareLink(base, petId, ref) {
    var cleanBase = String(base || "").split("#")[0].split("?")[0];
    return cleanBase + "?pet=" + encodeURIComponent(petId) +
      "&ref=" + encodeURIComponent(sanitizeRef(ref)) +
      "#/pet/" + encodeURIComponent(petId);
  }
  function parseShareParams(search, hash) {
    function get(src, key) {
      var m = new RegExp("[?&]" + key + "=([^&]+)").exec(src || "");
      return m ? decodeURIComponent(m[1].replace(/\+/g, " ")) : null;
    }
    var pet = get(search, "pet") || get(hash, "pet");
    if (!pet && hash) {
      var hm = /^#\/pet\/([A-Za-z0-9-]+)/.exec(hash);
      if (hm) pet = hm[1];
    }
    return { pet: pet || null,
             ref: sanitizeRef(get(search, "ref") || get(hash, "ref")) };
  }

  // Anti-abuse, client-side and honest about its limits: rate limits,
  // repeat-click detection, donation caps. Production needs server
  // enforcement (see ARCHITECTURE.md).
  function createRateLimiter(limit, windowMs) {
    var hits = [];
    return {
      check: function (now) {
        hits = hits.filter(function (t) { return now - t < windowMs; });
        if (hits.length >= limit) {
          return { ok: false, count: hits.length,
                   retryMs: windowMs - (now - hits[0]) };
        }
        hits.push(now);
        return { ok: true, count: hits.length };
      },
      count: function (now) {
        return hits.filter(function (t) {
          return now - t < windowMs;
        }).length;
      },
    };
  }
  var MAX_SIM_DONATION_MINOR = { MYR: 1000000, IDR: 10000000,
                                 SGD: 100000, USD: 100000 };
  // Validate + record a SIMULATED donation against a pet's remaining
  // target. Returns {ok, donation} or {ok:false, error, flags}.
  // Rapid repeat donations are flagged for the admin view and blocked
  // past the rate limit; amounts can never exceed the unfunded gap.
  function simulateDonation(state, pet, amountMinor, now, source) {
    var flags = [];
    var remaining = Math.max(0, pet.targetMinor - pet.raisedMinor);
    if (!isFinite(amountMinor) || amountMinor <= 0) {
      return { ok: false, error: "amount", flags: flags };
    }
    if (amountMinor > remaining) {
      return { ok: false, error: "exceeds", flags: flags,
               remainingMinor: remaining };
    }
    if (amountMinor > (MAX_SIM_DONATION_MINOR[pet.currency] || 100000)) {
      return { ok: false, error: "cap", flags: flags };
    }
    var recent = (state.donations || []).filter(function (d) {
      return now - d.at < 60000;
    });
    if (recent.length >= 3) flags.push("rapid-repeat");
    if (recent.length >= 5) {
      return { ok: false, error: "rate", flags: flags };
    }
    var donation = { id: makeId(), petId: pet.id,
      shelterId: pet.shelterId, amountMinor: Math.floor(amountMinor),
      currency: pet.currency, at: now, source: sanitizeRef(source),
      simulation: true, flags: flags };
    return { ok: true, donation: donation, flags: flags };
  }

  // Storage v2 with migration from the v1 queue-only format. Corrupt
  // or unknown data returns null (caller falls back to defaults).
  function defaultPlatformState() {
    return { v: 2, queue: [], budget: "150", donations: [],
             visits: {}, conversions: {}, shelterCosts: {},
             admin: { decisions: {}, hiddenPets: [] }, flags: [] };
  }
  // Normalise stored cost tables to per-shelterId entries. Legacy
  // storage keyed tables by currency code; those are copied to each
  // sample shelter whose own currency matches, so no edit is lost
  // and shelters stop sharing a table from then on.
  function normalizeShelterCosts(raw) {
    var out = {};
    if (!raw || typeof raw !== "object") return out;
    Object.keys(raw).forEach(function (key) {
      var val = raw[key];
      if (!val || typeof val !== "object") return;
      if (CURRENCIES[key] && val.dailyFood) {
        // Legacy per-currency table.
        SAMPLE_SHELTERS.forEach(function (sh) {
          if (sh.currency === key && !out[sh.id]) {
            out[sh.id] = { currency: key,
              table: JSON.parse(JSON.stringify(val)) };
          }
        });
      } else if (val.table || CURRENCIES[val.currency]) {
        out[key] = { currency: CURRENCIES[val.currency]
                       ? val.currency : undefined,
                     table: val.table || undefined };
      } else if (val.dailyFood) {
        out[key] = { table: val };
      }
    });
    return out;
  }
  function migrateState(data) {
    if (!data || typeof data !== "object") return null;
    if (data.v === 2) {
      var s = defaultPlatformState();
      if (Array.isArray(data.queue)) s.queue = data.queue.slice(0, 100);
      if (typeof data.budget === "string") s.budget = data.budget;
      if (Array.isArray(data.donations)) {
        s.donations = data.donations.slice(-200);
      }
      if (data.visits && typeof data.visits === "object") {
        s.visits = data.visits;
      }
      if (data.conversions && typeof data.conversions === "object") {
        s.conversions = data.conversions;
      }
      if (data.shelterCosts && typeof data.shelterCosts === "object") {
        s.shelterCosts = normalizeShelterCosts(data.shelterCosts);
      }
      if (data.admin && typeof data.admin === "object") s.admin = data.admin;
      if (Array.isArray(data.flags)) s.flags = data.flags.slice(-100);
      return s;
    }
    if (data.v === 1 && Array.isArray(data.queue)) {
      var m = defaultPlatformState();
      m.queue = data.queue.slice(0, 100);
      if (typeof data.budget === "string") m.budget = data.budget;
      return m;
    }
    return null;
  }

  var STRINGS = {
    en: {
      skip: "Skip to step 1",
      title: "Sponsor-a-Stay — fund the wait, not just the wish",
      metaDesc: "A rough estimate of which shelter pets may wait longest, with that wait priced in Malaysian ringgit (RM) as sponsor packages a donor can fund.",
      langGroup: "Language",
      badgeReal: "🐾 Demo — sample pets, model trained on 14,993 real starter listings",
      badgeSynthetic: "🐾 Demo — sample pets, synthetic-data model",
      lead: "Some pets wait months for a home, and every waiting day costs the shelter money. This tool gives a rough estimate of which pets may wait longest, prices that wait in Malaysian ringgit (RM), and turns it into a sponsor package a donor can fund.",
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
      breed: "Breed group", breedhint: "Optional, but it helps the estimate a lot. Leave as not sure if you do not know.",
      breedUnknown: "Not sure", breedMixed: "Mixed / local breed",
      breedDomestic: "Domestic cat (local breed)",
      breedCross: "Cross of named breeds", breedPure: "Named breed (purebred)",
      state: "State", stateUnknown: "Not sure / outside Malaysia",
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
      queueEmpty: "The queue is empty. Assess a pet above and add it to start a campaign queue.",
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
      notsurehint: "\u201CNot sure\u201D counts as not done yet, so the one-off cost (vaccination, deworming, sterilisation) is budgeted below. Choose \u201CYes\u201D only if it is already done.",
      riskWarn: function (auc, acc) {
        return "Honest limit: this model is only modestly better than " +
          "guessing (test AUC " + formatDecimal(auc, "en", 4) +
          " vs 0.50 for chance, about " +
          acc + "% accuracy). Use the risk as a rough guide for " +
          "prioritising, not a prediction for any individual pet.";
      },
      totalAssumption: "(planning assumption \u2014 replace with shelter prices)",
      clearqueue: "Clear queue",
      removeAria: function (name) { return "Remove " + name + " from the queue"; },
      calibCaption: "Calibration (test quintiles)",
      calibRange: "Predicted range", calibMean: "Mean predicted",
      calibObserved: "Observed", calibWilson: "Wilson 95%",
      segAgeLt: "Age <6m", segAgeMid: "Age 6\u201324m", segAgeGt: "Age >24m",
      methodModel: function (f) {
        return "Ensemble of logistic regression (40%) and LightGBM " +
          "gradient boosting (60%, 500 shallow trees running in your " +
          "browser) over " + f.features + " form-replicable features, " +
          "including coarse breed group and Malaysian state. Test set " +
          "n=" + f.n + ": AUC <b>" + f.auc + "</b>, log loss " +
          f.logLoss + ", Brier " + f.brier + " vs prevalence baseline " +
          "AUC " + f.baseAuc + ", log loss " + f.baseLogLoss +
          ", Brier " + f.baseBrier + ". Leakage checks: no ID columns " +
          "as features, zero split overlap, scaler fitted on training " +
          "partitions only; exact breed identity and rescuer identity " +
          "are never used." +
          (f.groupedAuc
            ? " Grouped-by-rescuer 5-fold CV (no rescuer on both " +
              "sides, pooled out-of-fold): AUC " + f.groupedAuc +
              ", n=" + f.groupedN + "."
            : "");
      },
      methodMoney: function (source) {
        return "Money: integer sen everywhere; daily cost rounded " +
          "half-up once; packages are daily \u00d7 days exactly; budget " +
          "allocation is highest-risk-first and allocated + unspent " +
          "always equals the budget to the sen. Inference is " +
          "client-side arithmetic: marginal cost RM 0, no server, no " +
          "paid API. Data source: " + source + ".";
      },
      queueStorageNote: "The queue is saved on this device only (browser storage), so it is still here after a reload. On a shared device, clear the queue when you are done.",
      methodCosts: "<b>Where the cost figures sit.</b> The demo table " +
        "(RM 6/day cat, RM 9/day dog before size/health adjustments, " +
        "plus one-off vaccination, deworming and sterilisation) is a " +
        "conservative planning assumption, not a measured shelter " +
        "price \u2014 well below basic commercial boarding in Malaysia " +
        "(from about RM 28/night for a cat, RM 35 for a dog). Its " +
        "one-off figures sit inside or below private-vet ranges " +
        "(Oyen's 2026 Malaysia guide) and below SPCA Selangor's " +
        "adoption packages (RM 280 cat / RM 350 dog, including " +
        "vaccination, deworming and compulsory sterilisation); " +
        "shelters should replace the table with their own figures. " +
        "Sources: " +
        "<a href='https://www.spca.org.my/what-you-can-do-to-help/adopt/'>" +
        "SPCA Selangor \u2014 Adopt</a>, " +
        "<a href='https://www.oyen.my/post/vet-cost-malaysia-2026'>" +
        "Oyen \u2014 vet costs in Malaysia 2026</a>, " +
        "<a href='https://pet-malaysia.com/en/blog/pet-boarding-malaysia/'>" +
        "pet-malaysia.com \u2014 pet boarding in Malaysia</a>.",
      dataWarnReal: "Model trained on the real competition starter data (14,993 historical listings; sample pets above are illustrative). Historical listings are not live shelter data, and associations are not causal effects.",
      modelNoteReal: " (held-out test, real starter data).",
      modelNoteSynthetic: " (synthetic pipeline check only).",
      dataWarnSynthetic: "⚠️ This build's model was trained on clearly-labelled synthetic data because no real starter dataset was attached. Metrics below validate the pipeline, not real-world performance.",
      simBanner: "Simulation — no real money moves. Sample shelters and pets; donations are recorded only on this device.",
      navLabel: "Platform", navHome: "Home", navExplore: "Explore pets",
      navAnalysis: "AI analysis", navShelter: "Shelter",
      navDonor: "My giving", navImpact: "Impact", navAdmin: "Admin",
      tagline: "Fund the Wait, Not Just the Wish.",
      heroLead: "Some pets wait months for a home. Sponsor-a-Stay uses a real model to estimate whose wait will be longest, prices that wait honestly, and turns it into sponsor packages anyone can fund.",
      heroCtaExplore: "Meet the pets waiting longest",
      heroCtaAnalysis: "Analyse a pet with AI",
      statWait: "of starter listings still waited after ~1 month",
      statListings: "real listings the model learned from",
      statAuc: "grouped-by-rescuer CV AUC (honest, not inflated)",
      statCost: "demo running cost on free static hosting",
      howTitle: "How it works",
      how1: "AI estimates the wait. A logistic + LightGBM ensemble scores long-stay risk from listing facts a shelter can enter in a minute.",
      how2: "The wait gets a price. A transparent shelter cost table turns expected days into food, medicine, vaccine and sterilisation line items.",
      how3: "Donors fund the wait. Packages and budget allocation send money to the highest-risk pets first, exact to the sen.",
      topTitle: "Waiting longest right now (sample)",
      topNote: "Ranked by model risk — the ordering our simulation found near-optimal for reaching pets that truly wait long.",
      viewAll: "View all pets",
      exploreTitle: "Explore pets",
      exploreLead: "Sample pets from sample shelters. Risk is computed live by the model from each pet's attributes; targets come from the shelter cost table.",
      searchLabel: "Search by name or shelter",
      sortLabel: "Sort by", sortRisk: "Highest risk (default)",
      sortPriority: "AI Rescue Priority", sortWaiting: "Waiting longest",
      sortGap: "Biggest funding gap",
      filterType: "Type", filterAll: "All",
      priorityExplain: "AI Rescue Priority = 80% model risk + 10% urgency (days already waiting, capped at 90) + 10% funding gap. In simulation on real data, risk-only ordering reached long-waiting pets slightly better, so risk stays the default; Priority is an opt-in fairness mode and its three components are always shown.",
      riskLabel: "Long-stay risk", waitingDays: function (d) { return "waiting " + d + " days"; },
      fundedOf: function (a, b, pct) { return a + " of " + b + " (" + pct + "%)"; },
      sampleTag: "sample",
      verifiedTag: "Simulated verification (sample shelter)",
      unverifiedTag: "Simulated verification pending (sample shelter)",
      sponsorBtn: "Sponsor", profileBtn: "Profile", shareBtn: "Share",
      backExplore: "← Back to explore",
      storyTitle: "Their story", needTitle: "What the wait costs",
      catFood: "Food", catMedicine: "Medicine", catVaccine: "Vaccination",
      catDeworm: "Deworming", catSterilize: "Sterilisation",
      catOther: "Other care & kennel",
      targetLabel: "Funding target", raisedLabel: "Raised (simulated)",
      remainingLabel: "Still needed",
      priorityTitle: "AI Rescue Priority components",
      compRisk: "Model risk", compUrgency: "Urgency",
      compGap: "Funding gap", compScore: "Priority score",
      packagesTitle: "Sponsor packages",
      checkoutTitle: "Sponsor checkout (simulation)",
      checkoutLead: "This is a simulated checkout. No payment is taken, no card is asked for, and nothing leaves this device. In production this step hands off to the shelter's payment provider.",
      amountLabel: "Donation amount", customAmount: "Custom amount",
      paySimBtn: "Pay (simulation)",
      checkoutFor: function (name) { return "Sponsoring " + name; },
      receiptTitle: "Simulated receipt",
      receiptBody: function (amt, name) { return "You simulated " + amt + " for " + name + ". No real money moved. The simulated donation is recorded in My giving on this device."; },
      errAmount: "Enter an amount above zero.",
      errExceeds: function (rem) { return "That is more than the remaining target (" + rem + "). Donations are capped at the costed need."; },
      errCap: "That amount is above the simulation cap for one donation.",
      errRate: "Too many simulated donations in a minute — paused by anti-abuse rate limiting. Wait a moment and try again.",
      flagRapid: "Flagged: rapid repeat donations (visible in Admin).",
      campaignTitle: "Campaign & sharing",
      campaignLead: "Share-to-Sponsor: every share link carries the pet and a source tag, so a shelter can see which shares turn into sponsorships. Visits and clicks are engagement, never counted as funds.",
      shareLinkLabel: "Share link for this pet",
      copyBtn: "Copy link", copiedMsg: "Link copied.",
      waBtn: "Share on WhatsApp",
      waText: function (name, risk) { return name + " may wait a long time for a home (AI long-stay risk " + risk + "%). Sponsor the wait: "; },
      funnelTitle: "This device's funnel (simulation)",
      funnelVisits: "Campaign visits", funnelCheckouts: "Simulated donations",
      funnelNote: "Counted locally on this device only. Engagement is not money: only recorded simulated donations change a pet's progress.",
      shelterTitle: "Shelter dashboard (simulation)",
      shelterLead: "A shelter sees its pets, simulated funds raised, how funds are used by category, and edits its own cost table in its own currency.",
      shelterPick: "Shelter", shelterPets: "Pets",
      shelterRaised: "Raised (simulated, incl. sample seed)",
      usageTitle: "Fund usage by category (simulated)",
      usageNote: "Simulated raised funds allocated across the same cost categories as the targets.",
      costTableTitle: "Shelter cost table",
      costTableLead: "Prices in the shelter's own currency, set by this shelter only — not a symbol swap, and not shared with other shelters. Editing recalculates every target for this shelter.",
      illustrativeNote: "Illustrative planning estimates — replace with the shelter's actual prices. Default tables for every country are planning assumptions, not measured shelter prices.",
      currencyLabel: "Currency",
      costDailyFoodCat: "Food per day (cat)", costDailyFoodDog: "Food per day (dog)",
      costDailyOtherCat: "Other care per day (cat)", costDailyOtherDog: "Other care per day (dog)",
      costVaccine: "Vaccination (one-off)", costDeworm: "Deworming (one-off)",
      costSterilCat: "Sterilisation (cat)", costSterilDog: "Sterilisation (dog)",
      costMedMinor: "Medicine per day (minor)", costMedSerious: "Medicine per day (serious)",
      saveCostsBtn: "Save cost table", costsSaved: "Cost table saved on this device; targets recalculated.",
      costsResetBtn: "Reset to defaults",
      donorTitle: "My giving (simulation)",
      donorLead: "Your simulated donations on this device. Nothing here is a real transaction.",
      donorEmpty: "No simulated donations yet. Explore the pets and sponsor a wait.",
      donorTotal: "Total simulated giving",
      donorPets: "Pets you sponsored", donorHistory: "History",
      impactDays: function (d) { return "about " + d + " days of care covered (simulated)"; },
      impactTitle: "Impact & transparency",
      impactLead: "What the model can and cannot do, what running this costs, and how abuse is resisted — stated plainly.",
      impactModelTitle: "The model, honestly",
      impactCostTitle: "Cost per 1,000 users",
      impactCostBody: "This demo: static files on free hosting, inference in the browser — RM 0 per 1,000 users, and RM 0 is only claimed for this demo. A production platform is not RM 0: budget roughly RM 25–150/month for hosting, database and domain at small scale (about RM 25–150 per 1,000 monthly users), plus payment-provider fees of roughly 1–3% per donation, paid either from donations with donor consent, a transparent platform fee, or a CSR sponsor. See ARCHITECTURE.md in the repository.",
      impactAbuseTitle: "Anti-abuse",
      impactAbuseBody: "Donations are capped at the costed remaining need, rapid repeat donations are rate-limited and flagged, share sources are tracked separately from money, and engagement is never displayed as funds. Client-side checks are a demo layer; production enforcement is server-side (ARCHITECTURE.md).",
      impactLimitsTitle: "Limitations",
      impactLimitsBody: "Historical starter listings, not live shelter data. Weakest for very young pets (AUC about 0.63–0.64 under 6 months) and listings without photos. Photo content, sentiment and Pawpularity are not used. Cost tables are planning assumptions until a partner shelter replaces them. No fundraising lift is claimed until tested with a real shelter.",
      adminTitle: "Admin dashboard (simulation)",
      adminLead: "Shelter verification queue, suspicious-activity flags and moderation — all simulated and stored only on this device.",
      adminVerifyTitle: "Shelter verification queue",
      adminApprove: "Approve", adminReject: "Reject",
      adminApproved: "approved (simulated)", adminRejected: "rejected (simulated)",
      adminPending: "pending review (sample)",
      adminFlagsTitle: "Suspicious activity flags",
      adminNoFlags: "No flags recorded on this device yet.",
      adminModerationTitle: "Moderation",
      adminHide: "Hide pet", adminShow: "Show pet", adminHidden: "hidden",
      analysisTitle: "AI risk & funding analysis",
      analysisLead: "The original 3-step tool, unchanged: enter any pet, see its risk and costed wait, then split a budget across the queue.",
      rankModeLabel: "Queue ranking",
      footerNote: "Sponsor-a-Stay — Fund the Wait, Not Just the Wish. Demo simulation; no real money moves.",
    },
    id: {
      skip: "Lompat ke langkah 1",
      title: "Sponsor-a-Stay — danai masa menunggu, bukan sekadar harapan",
      metaDesc: "Perkiraan kasar hewan shelter mana yang mungkin paling lama menunggu, dengan biaya menunggu dalam ringgit Malaysia (RM) yang diubah jadi paket sponsor untuk didanai donatur.",
      langGroup: "Bahasa",
      badgeReal: "🐾 Demo — hewan contoh, model dilatih dari 14.993 listing starter asli",
      badgeSynthetic: "🐾 Demo — hewan contoh, model data sintetis",
      lead: "Ada hewan yang menunggu berbulan-bulan untuk dapat rumah, dan setiap hari menunggu itu menghabiskan biaya shelter. Alat ini memberi perkiraan kasar hewan mana yang mungkin paling lama menunggu, menghitung biayanya dalam ringgit Malaysia (RM), lalu mengubahnya jadi paket sponsor yang bisa didanai donatur.",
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
      breed: "Kelompok ras", breedhint: "Opsional, tapi sangat membantu perkiraan. Biarkan tidak tahu kalau belum yakin.",
      breedUnknown: "Tidak tahu", breedMixed: "Campuran / ras lokal",
      breedDomestic: "Kucing domestik (ras lokal)",
      breedCross: "Silangan ras bernama", breedPure: "Ras bernama (purebred)",
      state: "Negara bagian", stateUnknown: "Tidak tahu / di luar Malaysia",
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
      queueEmpty: "Antrean kosong. Nilai hewan di atas lalu tambahkan untuk memulai antrean kampanye.",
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
      errMoney: "Masukkan jumlah seperti 50 atau 50,50 (ringgit, maks 2 angka desimal).",
      errToolong: "Nama maksimal 60 karakter.",
      errBudget: "Masukkan budget seperti 150 atau 150,50 (RM 0 sampai RM 100.000).",
      notsurehint: "\u201CTidak tahu\u201D dihitung sebagai belum dilakukan, jadi biaya sekali bayarnya (vaksinasi, obat cacing, sterilisasi) ikut dianggarkan di bawah. Pilih \u201CYa\u201D hanya bila sudah dilakukan.",
      riskWarn: function (auc, acc) {
        return "Batas jujurnya: model ini hanya sedikit lebih baik dari " +
          "tebakan (AUC uji " + formatDecimal(auc, "id", 4) +
          " vs 0,50 untuk acak, akurasi " +
          "sekitar " + acc + "%). Pakai risikonya sebagai panduan kasar " +
          "untuk memprioritaskan, bukan prediksi untuk hewan tertentu.";
      },
      totalAssumption: "(asumsi perencanaan \u2014 ganti dengan harga shelter)",
      clearqueue: "Kosongkan antrean",
      removeAria: function (name) { return "Hapus " + name + " dari antrean"; },
      calibCaption: "Kalibrasi (kuintil data uji)",
      calibRange: "Rentang prediksi", calibMean: "Rata-rata prediksi",
      calibObserved: "Teramati", calibWilson: "Wilson 95%",
      segAgeLt: "Umur <6 bln", segAgeMid: "Umur 6\u201324 bln",
      segAgeGt: "Umur >24 bln",
      methodModel: function (f) {
        return "Ensemble regresi logistik (40%) dan gradient boosting " +
          "LightGBM (60%, 500 pohon dangkal yang jalan di browser " +
          "kamu) atas " + f.features + " fitur yang bisa direplikasi " +
          "dari formulir, termasuk kelompok ras kasar dan negara " +
          "bagian Malaysia. Data uji n=" + f.n + ": AUC <b>" + f.auc +
          "</b>, log loss " + f.logLoss + ", Brier " + f.brier +
          " vs baseline prevalensi AUC " + f.baseAuc + ", log loss " +
          f.baseLogLoss + ", Brier " + f.baseBrier + ". Cek kebocoran " +
          "data: tidak ada kolom ID sebagai fitur, tidak ada tumpang " +
          "tindih antar-irisan, scaler hanya dipasang pada bagian " +
          "pelatihan; identitas ras persis dan identitas rescuer " +
          "tidak pernah dipakai." +
          (f.groupedAuc
            ? " CV 5-fold berkelompok per rescuer (tidak ada rescuer " +
              "di kedua sisi, out-of-fold gabungan): AUC " +
              f.groupedAuc + ", n=" + f.groupedN + "."
            : "");
      },
      methodMoney: function (source) {
        return "Uang: selalu sen bulat; biaya harian dibulatkan " +
          "half-up sekali; paket persis harian \u00d7 hari; alokasi " +
          "budget mendahulukan risiko tertinggi dan teralokasi + sisa " +
          "selalu sama dengan budget sampai sen. Inferensi adalah " +
          "hitung-hitungan di browser: biaya marjinal RM 0, tanpa " +
          "server, tanpa API berbayar. Sumber data: " + source + ".";
      },
      queueStorageNote: "Antrean tersimpan di perangkat ini saja (penyimpanan browser), jadi tetap ada setelah halaman dimuat ulang. Kalau perangkat dipakai bergantian, kosongkan antrean setelah selesai.",
      methodCosts: "<b>Di mana posisi angka biaya ini.</b> Tabel demo " +
        "(RM 6/hari kucing, RM 9/hari anjing sebelum penyesuaian " +
        "ukuran/kesehatan, plus vaksinasi, obat cacing, dan " +
        "sterilisasi sekali bayar) adalah asumsi perencanaan yang " +
        "konservatif, bukan harga shelter yang terukur \u2014 jauh di " +
        "bawah boarding komersial dasar di Malaysia (mulai sekitar " +
        "RM 28/malam untuk kucing, RM 35 untuk anjing). Angka sekali " +
        "bayarnya berada di dalam atau di bawah rentang vet swasta " +
        "(panduan Oyen 2026 untuk Malaysia) dan di bawah paket adopsi " +
        "SPCA Selangor (RM 280 kucing / RM 350 anjing, termasuk " +
        "vaksinasi, obat cacing, dan steril wajib); shelter sebaiknya " +
        "mengganti tabel ini dengan angka mereka sendiri. Sumber: " +
        "<a href='https://www.spca.org.my/what-you-can-do-to-help/adopt/'>" +
        "SPCA Selangor \u2014 Adopt</a>, " +
        "<a href='https://www.oyen.my/post/vet-cost-malaysia-2026'>" +
        "Oyen \u2014 biaya vet di Malaysia 2026</a>, " +
        "<a href='https://pet-malaysia.com/en/blog/pet-boarding-malaysia/'>" +
        "pet-malaysia.com \u2014 boarding hewan di Malaysia</a>.",
      dataWarnReal: "Model dilatih dari data starter asli lomba (14.993 listing historis; hewan contoh di atas hanya ilustrasi). Listing historis bukan data shelter live, dan asosiasi bukan efek sebab-akibat.",
      modelNoteReal: " (data uji terpisah, data starter asli).",
      modelNoteSynthetic: " (hanya cek pipeline data sintetis).",
      dataWarnSynthetic: "⚠️ Model versi ini dilatih dengan data sintetis berlabel jelas karena dataset asli tidak terpasang. Metrik di bawah membuktikan pipeline-nya jalan, bukan performa nyata.",
      simBanner: "Simulasi — tidak ada uang nyata yang bergerak. Shelter dan hewan contoh; donasi hanya tercatat di perangkat ini.",
      navLabel: "Platform", navHome: "Beranda", navExplore: "Jelajahi hewan",
      navAnalysis: "Analisis AI", navShelter: "Shelter",
      navDonor: "Donasiku", navImpact: "Dampak", navAdmin: "Admin",
      tagline: "Fund the Wait, Not Just the Wish.",
      heroLead: "Ada hewan yang menunggu berbulan-bulan untuk dapat rumah. Sponsor-a-Stay memakai model nyata untuk memperkirakan siapa yang paling lama menunggu, menghitung biayanya dengan jujur, lalu mengubahnya jadi paket sponsor yang bisa didanai siapa pun.",
      heroCtaExplore: "Lihat hewan yang paling lama menunggu",
      heroCtaAnalysis: "Analisis hewan dengan AI",
      statWait: "listing starter masih menunggu setelah ~1 bulan",
      statListings: "listing asli tempat model belajar",
      statAuc: "AUC CV berkelompok per rescuer (jujur, tidak digelembungkan)",
      statCost: "biaya menjalankan demo di hosting statis gratis",
      howTitle: "Cara kerjanya",
      how1: "AI memperkirakan masa tunggu. Ensemble logistik + LightGBM menilai risiko lama menunggu dari data listing yang bisa diisi shelter dalam semenit.",
      how2: "Masa tunggu diberi harga. Tabel biaya shelter yang transparan mengubah perkiraan hari jadi rincian makanan, obat, vaksin, dan sterilisasi.",
      how3: "Donatur mendanai masa tunggu. Paket dan alokasi budget mengirim dana ke hewan berisiko tertinggi dulu, pas sampai sen.",
      topTitle: "Paling lama menunggu saat ini (contoh)",
      topNote: "Diurutkan menurut risiko model — urutan yang dalam simulasi kami terbukti nyaris optimal untuk menjangkau hewan yang benar-benar lama menunggu.",
      viewAll: "Lihat semua hewan",
      exploreTitle: "Jelajahi hewan",
      exploreLead: "Hewan contoh dari shelter contoh. Risiko dihitung langsung oleh model dari atribut tiap hewan; target berasal dari tabel biaya shelter.",
      searchLabel: "Cari nama atau shelter",
      sortLabel: "Urutkan", sortRisk: "Risiko tertinggi (default)",
      sortPriority: "AI Rescue Priority", sortWaiting: "Paling lama menunggu",
      sortGap: "Kesenjangan dana terbesar",
      filterType: "Jenis", filterAll: "Semua",
      priorityExplain: "AI Rescue Priority = 80% risiko model + 10% urgensi (hari sudah menunggu, dibatasi 90) + 10% kesenjangan dana. Dalam simulasi pada data asli, urutan risiko-saja sedikit lebih baik menjangkau hewan yang lama menunggu, jadi risiko tetap default; Priority adalah mode keadilan pilihan, dan tiga komponennya selalu ditampilkan.",
      riskLabel: "Risiko lama menunggu", waitingDays: function (d) { return "menunggu " + d + " hari"; },
      fundedOf: function (a, b, pct) { return a + " dari " + b + " (" + pct + "%)"; },
      sampleTag: "contoh",
      verifiedTag: "Verifikasi simulasi (shelter contoh)",
      unverifiedTag: "Verifikasi simulasi tertunda (shelter contoh)",
      sponsorBtn: "Sponsori", profileBtn: "Profil", shareBtn: "Bagikan",
      backExplore: "← Kembali ke jelajahi",
      storyTitle: "Cerita mereka", needTitle: "Biaya selama menunggu",
      catFood: "Makanan", catMedicine: "Obat", catVaccine: "Vaksinasi",
      catDeworm: "Obat cacing", catSterilize: "Sterilisasi",
      catOther: "Perawatan lain & kandang",
      targetLabel: "Target dana", raisedLabel: "Terkumpul (simulasi)",
      remainingLabel: "Masih dibutuhkan",
      priorityTitle: "Komponen AI Rescue Priority",
      compRisk: "Risiko model", compUrgency: "Urgensi",
      compGap: "Kesenjangan dana", compScore: "Skor prioritas",
      packagesTitle: "Paket sponsor",
      checkoutTitle: "Checkout sponsor (simulasi)",
      checkoutLead: "Ini checkout simulasi. Tidak ada pembayaran yang diambil, tidak ada kartu yang diminta, dan tidak ada yang keluar dari perangkat ini. Di produksi, langkah ini diteruskan ke penyedia pembayaran shelter.",
      amountLabel: "Jumlah donasi", customAmount: "Jumlah bebas",
      paySimBtn: "Bayar (simulasi)",
      checkoutFor: function (name) { return "Mensponsori " + name; },
      receiptTitle: "Struk simulasi",
      receiptBody: function (amt, name) { return "Kamu mensimulasikan " + amt + " untuk " + name + ". Tidak ada uang nyata yang bergerak. Donasi simulasi tercatat di Donasiku pada perangkat ini."; },
      errAmount: "Masukkan jumlah di atas nol.",
      errExceeds: function (rem) { return "Jumlah itu melebihi sisa target (" + rem + "). Donasi dibatasi sebesar kebutuhan yang terhitung."; },
      errCap: "Jumlah itu di atas batas simulasi untuk satu donasi.",
      errRate: "Terlalu banyak donasi simulasi dalam semenit — dijeda oleh rate limit anti-abuse. Tunggu sebentar lalu coba lagi.",
      flagRapid: "Ditandai: donasi beruntun cepat (terlihat di Admin).",
      campaignTitle: "Kampanye & berbagi",
      campaignLead: "Share-to-Sponsor: setiap tautan berbagi membawa hewan dan label sumber, jadi shelter bisa melihat bagikan mana yang berubah jadi sponsor. Kunjungan dan klik adalah engagement, tidak pernah dihitung sebagai dana.",
      shareLinkLabel: "Tautan berbagi untuk hewan ini",
      copyBtn: "Salin tautan", copiedMsg: "Tautan disalin.",
      waBtn: "Bagikan via WhatsApp",
      waText: function (name, risk) { return name + " mungkin lama menunggu rumah (risiko AI lama menunggu " + risk + "%). Danai masa tunggunya: "; },
      funnelTitle: "Corong perangkat ini (simulasi)",
      funnelVisits: "Kunjungan kampanye", funnelCheckouts: "Donasi simulasi",
      funnelNote: "Dihitung lokal di perangkat ini saja. Engagement bukan uang: hanya donasi simulasi tercatat yang mengubah progress hewan.",
      shelterTitle: "Dashboard shelter (simulasi)",
      shelterLead: "Shelter melihat hewannya, dana simulasi terkumpul, penggunaan dana per kategori, dan mengedit tabel biayanya sendiri dalam mata uangnya sendiri.",
      shelterPick: "Shelter", shelterPets: "Hewan",
      shelterRaised: "Terkumpul (simulasi, termasuk seed contoh)",
      usageTitle: "Penggunaan dana per kategori (simulasi)",
      usageNote: "Dana simulasi terkumpul dialokasikan ke kategori biaya yang sama dengan targetnya.",
      costTableTitle: "Tabel biaya shelter",
      costTableLead: "Harga dalam mata uang shelter sendiri, diatur shelter ini saja — bukan sekadar ganti simbol, dan tidak berbagi dengan shelter lain. Mengedit akan menghitung ulang semua target shelter ini.",
      illustrativeNote: "Estimasi perencanaan ilustratif — ganti dengan harga aktual shelter. Tabel default semua negara adalah asumsi perencanaan, bukan harga shelter terukur.",
      currencyLabel: "Mata uang",
      costDailyFoodCat: "Makanan per hari (kucing)", costDailyFoodDog: "Makanan per hari (anjing)",
      costDailyOtherCat: "Perawatan lain per hari (kucing)", costDailyOtherDog: "Perawatan lain per hari (anjing)",
      costVaccine: "Vaksinasi (sekali bayar)", costDeworm: "Obat cacing (sekali bayar)",
      costSterilCat: "Sterilisasi (kucing)", costSterilDog: "Sterilisasi (anjing)",
      costMedMinor: "Obat per hari (ringan)", costMedSerious: "Obat per hari (serius)",
      saveCostsBtn: "Simpan tabel biaya", costsSaved: "Tabel biaya tersimpan di perangkat ini; target dihitung ulang.",
      costsResetBtn: "Atur ulang ke default",
      donorTitle: "Donasiku (simulasi)",
      donorLead: "Donasi simulasimu di perangkat ini. Tidak ada transaksi nyata di sini.",
      donorEmpty: "Belum ada donasi simulasi. Jelajahi hewannya dan sponsori masa tunggunya.",
      donorTotal: "Total donasi simulasi",
      donorPets: "Hewan yang kamu sponsori", donorHistory: "Riwayat",
      impactDays: function (d) { return "sekitar " + d + " hari perawatan tertutup (simulasi)"; },
      impactTitle: "Dampak & transparansi",
      impactLead: "Apa yang bisa dan tidak bisa dilakukan model, berapa biaya menjalankannya, dan bagaimana penyalahgunaan dilawan — dinyatakan apa adanya.",
      impactModelTitle: "Modelnya, dengan jujur",
      impactCostTitle: "Biaya per 1.000 pengguna",
      impactCostBody: "Demo ini: file statis di hosting gratis, inferensi di browser — RM 0 per 1.000 pengguna, dan RM 0 hanya diklaim untuk demo ini. Platform produksi bukan RM 0: anggarkan kira-kira RM 25–150/bulan untuk hosting, database, dan domain pada skala kecil (sekitar RM 25–150 per 1.000 pengguna bulanan), ditambah biaya penyedia pembayaran kira-kira 1–3% per donasi, dibayar dari donasi dengan persetujuan donatur, biaya platform yang transparan, atau sponsor CSR. Lihat ARCHITECTURE.md di repositori.",
      impactAbuseTitle: "Anti-abuse",
      impactAbuseBody: "Donasi dibatasi sebesar sisa kebutuhan terhitung, donasi beruntun cepat di-rate-limit dan ditandai, sumber berbagi dilacak terpisah dari uang, dan engagement tidak pernah ditampilkan sebagai dana. Pemeriksaan di browser adalah lapisan demo; penegakan produksi ada di server (ARCHITECTURE.md).",
      impactLimitsTitle: "Keterbatasan",
      impactLimitsBody: "Listing starter historis, bukan data shelter live. Paling lemah untuk hewan sangat muda (AUC sekitar 0,63–0,64 di bawah 6 bulan) dan listing tanpa foto. Konten foto, sentimen, dan Pawpularity belum dipakai. Tabel biaya adalah asumsi perencanaan sampai shelter mitra menggantinya. Tidak ada klaim kenaikan dana sampai diuji dengan shelter nyata.",
      adminTitle: "Dashboard admin (simulasi)",
      adminLead: "Antrean verifikasi shelter, tanda aktivitas mencurigakan, dan moderasi — semua simulasi dan hanya tersimpan di perangkat ini.",
      adminVerifyTitle: "Antrean verifikasi shelter",
      adminApprove: "Setujui", adminReject: "Tolak",
      adminApproved: "disetujui (simulasi)", adminRejected: "ditolak (simulasi)",
      adminPending: "menunggu tinjauan (contoh)",
      adminFlagsTitle: "Tanda aktivitas mencurigakan",
      adminNoFlags: "Belum ada tanda tercatat di perangkat ini.",
      adminModerationTitle: "Moderasi",
      adminHide: "Sembunyikan hewan", adminShow: "Tampilkan hewan", adminHidden: "disembunyikan",
      analysisTitle: "Analisis risiko & pendanaan AI",
      analysisLead: "Alat 3 langkah aslinya, tidak berubah: isi hewan apa pun, lihat risiko dan biaya tunggunya, lalu bagi budget ke antrean.",
      rankModeLabel: "Urutan antrean",
      footerNote: "Sponsor-a-Stay — Fund the Wait, Not Just the Wish. Demo simulasi; tidak ada uang nyata yang bergerak.",
    },
  };


  var api = { featurise: featurise, predictRisk: predictRisk,
    riskInterval: riskInterval, contributions: contributions,
    estimateNeed: estimateNeed, sponsorPackages: sponsorPackages,
    allocateBudget: allocateBudget, makeId: makeId,
    parseMoneySen: parseMoneySen,
    formatRM: formatRM, formatDecimal: formatDecimal,
    formatInt: formatInt, formatTrim: formatTrim, validatePet: validatePet,
    expectedDays: expectedDays, roundHalfUp: roundHalfUp,
    CURRENCIES: CURRENCIES, DEFAULT_COST_TABLES: DEFAULT_COST_TABLES,
    formatMoney: formatMoney, parseMoneyMinor: parseMoneyMinor,
    estimateNeedTable: estimateNeedTable,
    priorityScore: priorityScore, rankPets: rankPets,
    allocateBudgetMode: allocateBudgetMode,
    SAMPLE_SHELTERS: SAMPLE_SHELTERS, SAMPLE_PETS: SAMPLE_PETS,
    computeSamplePets: computeSamplePets,
    shelterCostEntry: shelterCostEntry,
    normalizeShelterCosts: normalizeShelterCosts,
    sanitizeRef: sanitizeRef, buildShareLink: buildShareLink,
    parseShareParams: parseShareParams,
    createRateLimiter: createRateLimiter,
    simulateDonation: simulateDonation,
    defaultPlatformState: defaultPlatformState,
    migrateState: migrateState,
    STRINGS: STRINGS };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.SponsorApp = api;

  // ------------------------------------------------------------ browser --
  if (typeof document === "undefined") return;
  var model = root.SPONSOR_MODEL;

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
  function pct1(x) { return formatDecimal(x * 100, lang, 1); }
  function pct0(x) { return String(Math.round(x * 100)); }

  var queue = [], current = null, chosenPkg = "days30";
  var platformState = defaultPlatformState();
  var STORE_KEY = "sponsor-a-stay-v2";
  var STORE_KEY_V1 = "sponsor-a-stay-v1";
  function saveState() {
    try {
      var state = (typeof platformState !== "undefined" && platformState)
        ? platformState : defaultPlatformState();
      state.v = 2;
      state.budget = $("budget-num").value;
      state.queue = queue.map(function (a) {
        return { id: a.id, sample: a.sample, pet: a.pet,
                 daysWaiting: a.daysWaiting || 0 };
      });
      localStorage.setItem(STORE_KEY, JSON.stringify(state));
    } catch (e) { /* storage unavailable (e.g. some file:// setups) */ }
  }
  function cleanPet(raw) {
    if (!raw || typeof raw !== "object") return null;
    function num(v, lo, hi, dflt) {
      v = +v;
      return isFinite(v) ? Math.min(hi, Math.max(lo, v)) : dflt;
    }
    function oneOf(v, list, dflt) {
      return list.indexOf(v) >= 0 ? v : dflt;
    }
    var name = String(raw.name || "").slice(0, 60);
    return {
      name: name, hasName: name.trim() !== "",
      type: oneOf(raw.type, ["cat", "dog"], "cat"),
      ageMonths: num(raw.ageMonths, 0, 240, 12),
      gender: oneOf(raw.gender, ["male", "female", "mixed"], "female"),
      maturitySize: Math.round(num(raw.maturitySize, 1, 4, 2)),
      furLength: Math.round(num(raw.furLength, 1, 3, 1)),
      vaccinated: oneOf(raw.vaccinated, ["yes", "no", "not-sure"], "not-sure"),
      dewormed: oneOf(raw.dewormed, ["yes", "no", "not-sure"], "not-sure"),
      sterilized: oneOf(raw.sterilized, ["yes", "no", "not-sure"], "no"),
      health: Math.round(num(raw.health, 1, 3, 1)),
      quantity: Math.round(num(raw.quantity, 1, 10, 1)),
      fee: num(raw.fee, 0, 100000, 0),
      videoAmt: Math.round(num(raw.videoAmt, 0, 5, 0)),
      photoAmt: Math.round(num(raw.photoAmt, 0, 30, 0)),
      descriptionLen: Math.round(num(raw.descriptionLen, 0, 100000, 0)),
      colorCount: Math.round(num(raw.colorCount, 1, 3, 1)),
      breedGroup: oneOf(raw.breedGroup,
        ["mixed", "domestic", "cross", "pure", "unknown"], "unknown"),
      state: (typeof raw.state === "number" && raw.state > 0)
        ? Math.round(raw.state) : "unknown",
    };
  }
  // Returns true if a saved state existed (even an empty queue, which
  // the user chose by clearing it); false on first visit / bad data.
  function restoreState() {
    var raw = null, data = null;
    try {
      raw = localStorage.getItem(STORE_KEY) ||
        localStorage.getItem(STORE_KEY_V1);
    } catch (e) { return false; }
    if (!raw) return false;
    try { data = JSON.parse(raw); } catch (e) { return false; }
    data = migrateState(data);
    if (!data) return false;
    platformState = data;
    var seen = {};
    data.queue.slice(0, 100).forEach(function (item) {
      if (!item || typeof item !== "object") return;
      var pet = cleanPet(item.pet);
      if (!pet) return;
      var a = assess(pet, !!item.sample);
      if (typeof item.id === "string" &&
          /^[A-Za-z0-9-]{1,80}$/.test(item.id) && !seen[item.id]) {
        a.id = item.id;
      }
      if (typeof item.daysWaiting === "number") {
        a.daysWaiting = Math.max(0, Math.min(3650, item.daysWaiting));
      }
      seen[a.id] = true;
      queue.push(a);
    });
    if (typeof data.budget === "string" &&
        parseMoneySen(data.budget) !== null &&
        parseMoneySen(data.budget) <= 10000000) {
      $("budget-num").value = data.budget;
      $("budget-range").value =
        Math.min(1000, parseMoneySen(data.budget) / 100);
    }
    return true;
  }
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
    return { id: makeId(), name: pet.name || "", pet: pet, risk: risk,
             bin: bin, need: need, sample: !!isSample };
  }

  function displayName(a) { return a.name || t().unnamed; }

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
          (c.value > 0 ? "+" : "") + formatDecimal(c.value, lang, 2) +
          ")</li>";
      }).join("");
    }
    var bd = a.need.breakdown;
    var rows = "<tr><td>" + s.dailyCare + "</td><td>" +
      s.dailyCalc(formatRM(bd.baseSen, lang), formatTrim(bd.sizeMult, lang, 2),
                  bd.healthSen ? formatRM(bd.healthSen, lang) : null,
                  bd.quantity) +
      "</td><td class='num'>" + formatRM(a.need.dailySen, lang) + "</td></tr>" +
      "<tr><td>" + s.stay(a.need.expectedDays) + "</td><td>" +
      s.stayCalc(formatRM(a.need.dailySen, lang), a.need.expectedDays) +
      "</td><td class='num'>" + formatRM(a.need.staySen, lang) + "</td></tr>" +
      a.need.oneOff.map(function (i) {
        return "<tr><td>" + s[i.key] + "</td><td>—</td>" +
          "<td class='num'>" + formatRM(i.sen, lang) + "</td></tr>";
      }).join("") +
      "<tr><th>" + s.total + " <span class='assump-tag'>" +
      s.totalAssumption + "</span></th><th></th><th class='num'>" +
      formatRM(a.need.totalSen, lang) + "</th></tr>";

    $("result").innerHTML =
      "<p class='risk-head' tabindex='-1' id='result-head'>" +
      esc(s.riskOf(displayName(a))) + " <span class='band'>" + band + "</span></p>" +
      "<div class='bar' role='meter' aria-valuemin='0' aria-valuemax='100' " +
      "aria-valuenow='" + Math.round(a.risk * 100) + "' aria-label='" +
      esc(band) + " " + pct1(a.risk) + "%'><i style='width:" +
      Math.round(a.risk * 100) + "%'></i></div>" +
      "<p>" + (a.bin
        ? s.interval(pct1(a.risk), pct0(a.bin.wilson95[0]),
                     pct0(a.bin.wilson95[1]), pct0(a.bin.observed_rate),
                     formatInt(a.bin.n, lang))
        : pct1(a.risk) + "%") + "</p>" +
      "<p class='warn'>" + s.riskWarn(model.metrics.model_test_calibrated.auc,
        Math.round(model.metrics.model_test_calibrated["accuracy_at_0.5"] * 100)) + "</p>" +
      (up.length ? "<h3>" + s.factorsUp + "</h3><ul>" +
        factorList(up, "↑") + "</ul>" : "") +
      (down.length ? "<h3>" + s.factorsDown + "</h3><ul>" +
        factorList(down, "↓") + "</ul>" : "") +
      "<table><caption>" + s.costTitle + "</caption><thead><tr><th>" +
      s.colItem + "</th><th>" + s.colCalc + "</th><th class='num'>" +
      s.colAmt + "</th></tr></thead><tbody>" + rows + "</tbody></table>" +
      (a.need.daysLow != null ? "<p>" + s.stayRange(a.need.daysLow,
        a.need.daysHigh, formatRM(a.need.totalLowSen, lang),
        formatRM(a.need.totalHighSen, lang)) + "</p>" : "") +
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
          "<span class='amt'>" + formatRM(pk.sen, lang) + "</span></label>";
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
    el.innerHTML = t().pkgChosen(esc(pkgLabel(pk)), formatRM(pk.sen, lang),
                                  esc(displayName(current)));
  }

  function renderQueue() {
    var s = t();
    $("clear-queue").disabled = !queue.length;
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
    var rankMode = ($("rank-mode") || {}).value || "risk";
    var alloc = allocateBudgetMode(queue, budgetSen, rankMode);
    var byId = {};
    alloc.plan.forEach(function (p) { byId[p.id] = p; });
    var ordered = rankPets(queue, rankMode);
    $("queue").innerHTML = "<ul class='queue'>" + ordered.map(function (a) {
      var got = byId[a.id];
      return "<li><div class='row'><span><b>" + esc(displayName(a)) + "</b> " +
        (a.sample ? "<span class='sample-tag'>" + s.sample + "</span>" : "") +
        "<br>" + s.needLine(pct1(a.risk), formatRM(a.need.totalSen, lang)) +
        (rankMode === "priority" ? "<br>" + priorityLine(a) : "") +
        (got ? "<br>" + s.allocated(formatRM(got.sen, lang),
                                     formatDecimal(got.coversPct, lang, 1),
                                     got.daysCovered) : "") +
        "</span><button type='button' class='small' data-remove='" +
        esc(a.id) + "' aria-label='" + esc(s.removeAria(displayName(a))) +
        "'>" + s.remove + "</button></div></li>";
    }).join("") + "</ul><p>" + s.budgetSummary(
      formatRM(alloc.allocatedSen, lang), formatRM(alloc.unspentSen, lang),
      formatRM(budgetSen, lang)) + "</p>";
    Array.prototype.forEach.call(
      document.querySelectorAll("[data-remove]"), function (btn) {
        btn.addEventListener("click", function () {
          var id = btn.getAttribute("data-remove");
          queue = queue.filter(function (a) { return a.id !== id; });
          saveState();
          renderQueue();
        });
      });
  }

  // Thousands separators in the model's source label follow the UI
  // language (14,993 EN / 14.993 ID); the label text itself is the
  // model's own provenance string.
  function localizeSource(s) {
    if (lang !== "id") return s;
    var out = String(s), prev;
    do { prev = out; out = out.replace(/(\d),(\d{3}\b)/g, "$1.$2"); }
    while (out !== prev);
    return out;
  }

  function renderMethod() {
    var s = t(), m = model.metrics;
    var calRows = (model.calibration_bins || []).map(function (b) {
      return "<tr><td>" + pct0(b.p_min) + "–" + pct0(b.p_max) +
        "%</td><td class='num'>" + formatInt(b.n, lang) +
        "</td><td class='num'>" +
        pct1(b.mean_predicted) + "%</td><td class='num'>" +
        pct1(b.observed_rate) + "%</td><td class='num'>" +
        pct0(b.wilson95[0]) + "–" + pct0(b.wilson95[1]) + "%</td></tr>";
    }).join("");
    var seg = m.segment_metrics_test || {};
    function segLine(key, label) {
      return seg[key] ? "<li>" + label + ": AUC " +
        formatDecimal(seg[key].auc, lang, 4) +
        ", n=" + formatInt(seg[key].n, lang) + "</li>" : "";
    }
    $("method-body").innerHTML =
      "<p>" + (model.is_synthetic ? s.dataWarnSynthetic : s.dataWarnReal) + "</p>" +
      "<p>" + s.methodModel({
        features: model.features.length,
        a: formatDecimal(model.calibration.a, lang, 6),
        b: formatDecimal(model.calibration.b, lang, 6),
        n: formatInt(m.model_test_calibrated.n, lang),
        auc: formatDecimal(m.model_test_calibrated.auc, lang, 4),
        logLoss: formatDecimal(m.model_test_calibrated.log_loss, lang, 4),
        brier: formatDecimal(m.model_test_calibrated.brier, lang, 4),
        baseAuc: formatDecimal(m.baseline_prevalence_test.auc, lang, 4),
        baseLogLoss: formatDecimal(m.baseline_prevalence_test.log_loss,
                                   lang, 4),
        baseBrier: formatDecimal(m.baseline_prevalence_test.brier, lang, 4),
        groupedAuc: m.grouped_rescuer_validation
          ? formatDecimal(m.grouped_rescuer_validation
              .model_grouped_test_calibrated.auc, lang, 4)
          : null,
        groupedN: m.grouped_rescuer_validation
          ? formatInt(m.grouped_rescuer_validation.test_n, lang) : null,
      }) + "</p>" +
      "<ul>" + segLine("cat", s.cat) + segLine("dog", s.dog) +
      segLine("age_lt_6m", s.segAgeLt) + segLine("age_6_24m", s.segAgeMid) +
      segLine("age_gt_24m", s.segAgeGt) + "</ul>" +
      "<table><caption>" + s.calibCaption + "</caption><thead><tr>" +
      "<th>" + s.calibRange + "</th><th class='num'>n</th>" +
      "<th class='num'>" + s.calibMean + "</th><th class='num'>" +
      s.calibObserved + "</th><th class='num'>" + s.calibWilson +
      "</th></tr></thead><tbody>" + calRows +
      "</tbody></table>" +
      "<p>" + s.methodCosts + "</p>" +
      "<p>" + s.methodMoney(esc(localizeSource(model.data_source))) +
      "</p>";
    $("model-note").textContent =
      "Sponsor-a-Stay v" + model.version + " · " +
      localizeSource(model.data_source) +
      (lang === "id" ? " · AUC uji " : " · test AUC ") +
      formatDecimal(m.model_test_calibrated.auc, lang, 4) +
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
    var fn = $("footer-note");
    if (fn) fn.textContent = t().footerNote;
    if (typeof renderPlatform === "function") renderPlatform();
  }

  function readRaw() {
    return { name: $("f-name").value, type: $("f-type").value,
      age: $("f-age").value, gender: $("f-gender").value,
      size: $("f-size").value, fur: $("f-fur").value,
      vaccinated: $("f-vaccinated").value, dewormed: $("f-dewormed").value,
      sterilized: $("f-sterilized").value, health: $("f-health").value,
      quantity: $("f-quantity").value, fee: $("f-fee").value,
      video: $("f-video").value, photo: $("f-photo").value,
      colors: $("f-colors").value, desc: $("f-desc").value,
      breedGroup: $("f-breed").value, state: $("f-state").value };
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
    var copy = {};
    Object.keys(current).forEach(function (k) { copy[k] = current[k]; });
    copy.id = makeId();
    queue.push(copy);
    saveState();
    renderQueue();
    $("step3-h").setAttribute("tabindex", "-1");
    $("step3-h").focus();
  });

  $("clear-queue").addEventListener("click", function () {
    queue = [];
    saveState();
    renderQueue();
  });

  function updateSliderText() {
    // Screen readers announce the slider's own value; amounts typed
    // above RM 1,000 live in the number field (see the hint text).
    $("budget-range").setAttribute("aria-valuetext",
      formatRM(Math.round(+$("budget-range").value * 100), lang));
  }
  $("budget-num").addEventListener("input", function () {
    var sen = parseMoneySen($("budget-num").value);
    if (sen !== null) $("budget-range").value = Math.min(1000, sen / 100);
    updateSliderText();
    saveState();
    renderQueue();
  });
  $("budget-range").addEventListener("input", function () {
    $("budget-num").value = $("budget-range").value;
    updateSliderText();
    saveState();
    renderQueue();
  });
  $("lang-en").addEventListener("click", function () {
    lang = "en"; applyLanguage();
  });
  $("lang-id").addEventListener("click", function () {
    lang = "id"; applyLanguage();
  });

  // -------------------------------------- platform views (simulation) --
  var checkoutPetId = null, checkoutAmountMinor = null;
  var exploreState = { q: "", type: "all", sort: "risk" };
  var shelterPickId = SAMPLE_SHELTERS[0].id;
  var shareSource = "direct";
  var clickLimiter = createRateLimiter(30, 10000);

  function platformPets() {
    var pets = computeSamplePets(model, platformState.shelterCosts);
    var donated = {};
    platformState.donations.forEach(function (d) {
      donated[d.petId] = (donated[d.petId] || 0) + d.amountMinor;
    });
    pets.forEach(function (p) {
      p.raisedMinor = Math.min(p.targetMinor,
        p.seedRaisedMinor + (donated[p.id] || 0));
    });
    return pets;
  }
  function shelterById(id) {
    return SAMPLE_SHELTERS.filter(function (s) { return s.id === id; })[0];
  }
  function simBanner() {
    return "<p class='sim-banner' role='note'>⚠ " + esc(t().simBanner) +
      "</p>";
  }
  // Inline SVG pet illustration (no photos: competition photos may not
  // be redistributed). Consistent style, colour varies per pet.
  function petSvg(p, big) {
    var c = p.color || "#c97b3f";
    var ears = p.pet.type === "cat"
      ? "<path d='M38 34 L46 14 L58 30 Z' fill='" + c + "'/>" +
        "<path d='M82 34 L74 14 L62 30 Z' fill='" + c + "'/>"
      : "<ellipse cx='34' cy='46' rx='10' ry='20' fill='" + c + "'/>" +
        "<ellipse cx='86' cy='46' rx='10' ry='20' fill='" + c + "'/>";
    return "<svg class='pet-art" + (big ? " big" : "") +
      "' viewBox='0 0 120 110' role='img' aria-label='" +
      esc(p.name + " (" + t().sampleTag + ")") + "'>" +
      "<rect width='120' height='110' rx='14' fill='var(--soft)'/>" +
      ears +
      "<circle cx='60' cy='56' r='30' fill='" + c + "'/>" +
      "<ellipse cx='60' cy='68' rx='14' ry='10' fill='#fff4e6'/>" +
      "<circle cx='49' cy='52' r='3.4' fill='#2b2118'/>" +
      "<circle cx='71' cy='52' r='3.4' fill='#2b2118'/>" +
      "<ellipse cx='60' cy='64' rx='4' ry='3' fill='#2b2118'/>" +
      "<path d='M52 74 Q60 80 68 74' stroke='#2b2118' fill='none' " +
      "stroke-width='2.4' stroke-linecap='round'/></svg>";
  }
  function progressBar(p) {
    var pct = p.targetMinor > 0
      ? Math.min(100, Math.round(100 * p.raisedMinor / p.targetMinor)) : 0;
    return "<div class='bar fund' role='meter' aria-valuemin='0' " +
      "aria-valuemax='100' aria-valuenow='" + pct + "' aria-label='" +
      esc(t().fundedOf(formatMoney(p.raisedMinor, p.currency, lang),
        formatMoney(p.targetMinor, p.currency, lang), pct)) +
      "'><i style='width:" + pct + "%'></i></div>" +
      "<p class='hint'>" + esc(t().fundedOf(
        formatMoney(p.raisedMinor, p.currency, lang),
        formatMoney(p.targetMinor, p.currency, lang), pct)) + "</p>";
  }
  function priorityLine(p) {
    var pr = priorityScore(p);
    return "<p class='hint'>" + esc(t().compRisk) + " " +
      pct0(pr.risk) + "% · " + esc(t().compUrgency) + " " +
      pct0(pr.urgency) + "% · " + esc(t().compGap) + " " +
      pct0(pr.gap) + "% · <b>" + esc(t().compScore) + " " +
      formatDecimal(pr.score, lang, 2) + "</b></p>";
  }
  function petCard(p) {
    var sh = shelterById(p.shelterId);
    return "<article class='pet-card'>" + petSvg(p) +
      "<h3>" + esc(p.name) + " <span class='sample-tag'>" +
      esc(t().sampleTag) + "</span></h3>" +
      "<p class='hint'>" + esc(sh.name) + " · " + esc(sh.city) +
      " · " + esc(sh.verified ? t().verifiedTag : t().unverifiedTag) +
      "</p>" +
      "<p><b>" + esc(t().riskLabel) + ": " + pct1(p.risk) + "%</b> · " +
      esc(t().waitingDays(p.daysWaiting)) + "</p>" +
      progressBar(p) + priorityLine(p) +
      "<p class='card-actions'>" +
      "<a class='btn' href='#/pet/" + p.id + "'>" + esc(t().profileBtn) +
      "</a> <a class='btn primary-link' href='#/checkout/" + p.id +
      "'>" + esc(t().sponsorBtn) + "</a> <a class='btn' href='#/campaign/" +
      p.id + "'>" + esc(t().shareBtn) + "</a></p></article>";
  }
  function visiblePets() {
    var hidden = (platformState.admin &&
      platformState.admin.hiddenPets) || [];
    return platformPets().filter(function (p) {
      return hidden.indexOf(p.id) < 0;
    });
  }

  function renderHome(el) {
    var top = rankPets(visiblePets(), "risk").slice(0, 3);
    el.innerHTML = simBanner() +
      "<div class='hero'><p class='tagline'>" + esc(t().tagline) + "</p>" +
      "<p class='lead'>" + esc(t().heroLead) + "</p>" +
      "<p><a class='btn primary-link big' href='#/explore'>" +
      esc(t().heroCtaExplore) + "</a> <a class='btn big' " +
      "href='#/analysis'>" + esc(t().heroCtaAnalysis) + "</a></p></div>" +
      "<ul class='stats'>" +
      "<li><b>49" + (lang === "id" ? "," : ".") + "7%</b><span>" +
      esc(t().statWait) + "</span></li>" +
      "<li><b>" + formatInt(14993, lang) + "</b><span>" +
      esc(t().statListings) + "</span></li>" +
      "<li><b>" + formatDecimal(0.6872, lang, 4) + "</b><span>" +
      esc(t().statAuc) + "</span></li>" +
      "<li><b>RM 0</b><span>" + esc(t().statCost) + "</span></li></ul>" +
      "<section class='card'><h2>" + esc(t().howTitle) + "</h2><ol>" +
      "<li>" + esc(t().how1) + "</li><li>" + esc(t().how2) +
      "</li><li>" + esc(t().how3) + "</li></ol></section>" +
      "<section><h2>" + esc(t().topTitle) + "</h2><p class='hint'>" +
      esc(t().topNote) + "</p><div class='pet-grid'>" +
      top.map(petCard).join("") + "</div>" +
      "<p><a class='btn' href='#/explore'>" + esc(t().viewAll) +
      "</a></p></section>";
  }
  function renderExplore(el) {
    var pets = visiblePets().filter(function (p) {
      if (exploreState.type !== "all" && p.pet.type !== exploreState.type) {
        return false;
      }
      var hay = (p.name + " " + shelterById(p.shelterId).name)
        .toLowerCase();
      return hay.indexOf(exploreState.q.toLowerCase()) >= 0;
    });
    if (exploreState.sort === "gap") {
      pets = pets.slice().sort(function (a, b) {
        return priorityScore(b).gap - priorityScore(a).gap;
      });
    } else {
      pets = rankPets(pets, exploreState.sort);
    }
    el.innerHTML = simBanner() + "<h2>" + esc(t().exploreTitle) +
      "</h2><p class='lead'>" + esc(t().exploreLead) + "</p>" +
      "<div class='fields'><div class='field'><label for='ex-q'>" +
      esc(t().searchLabel) + "</label><input id='ex-q' type='search' " +
      "value='" + esc(exploreState.q) + "'></div>" +
      "<div class='field'><label for='ex-type'>" + esc(t().filterType) +
      "</label><select id='ex-type'>" +
      ["all", "cat", "dog"].map(function (v) {
        return "<option value='" + v + "'" +
          (exploreState.type === v ? " selected" : "") + ">" +
          esc(v === "all" ? t().filterAll : t()[v]) + "</option>";
      }).join("") + "</select></div>" +
      "<div class='field'><label for='ex-sort'>" + esc(t().sortLabel) +
      "</label><select id='ex-sort'>" +
      [["risk", t().sortRisk], ["priority", t().sortPriority],
       ["waiting", t().sortWaiting], ["gap", t().sortGap]]
        .map(function (o) {
          return "<option value='" + o[0] + "'" +
            (exploreState.sort === o[0] ? " selected" : "") + ">" +
            esc(o[1]) + "</option>";
        }).join("") + "</select></div></div>" +
      "<p class='warn'>" + esc(t().priorityExplain) + "</p>" +
      "<div class='pet-grid'>" + pets.map(petCard).join("") + "</div>";
    $("ex-q").addEventListener("input", function () {
      exploreState.q = this.value;
      var pos = this.selectionStart;
      renderExplore(el);
      var q = $("ex-q"); q.focus();
      try { q.setSelectionRange(pos, pos); } catch (e) {}
    });
    $("ex-type").addEventListener("change", function () {
      exploreState.type = this.value; renderExplore(el);
    });
    $("ex-sort").addEventListener("change", function () {
      exploreState.sort = this.value; renderExplore(el);
    });
  }
  function categoryRows(p) {
    var labels = { food: t().catFood, medicine: t().catMedicine,
      vaccine: t().catVaccine, deworm: t().catDeworm,
      sterilize: t().catSterilize, other: t().catOther };
    return Object.keys(labels).filter(function (k) {
      return p.need.categories[k] > 0;
    }).map(function (k) {
      return "<tr><td>" + esc(labels[k]) + "</td><td class='num'>" +
        formatMoney(p.need.categories[k], p.currency, lang) +
        "</td></tr>";
    }).join("");
  }
  function renderPet(el, id) {
    var p = platformPets().filter(function (x) { return x.id === id; })[0];
    if (!p) { renderExplore(el); return; }
    var sh = shelterById(p.shelterId);
    var pkgs = [7, 30].map(function (d) {
      return { days: d, minor: p.need.dailyMinor * d };
    });
    el.innerHTML = simBanner() +
      "<p><a href='#/explore'>" + esc(t().backExplore) + "</a></p>" +
      "<div class='profile'>" + petSvg(p, true) + "<div>" +
      "<h2>" + esc(p.name) + " <span class='sample-tag'>" +
      esc(t().sampleTag) + "</span></h2>" +
      "<p class='hint'>" + esc(sh.name) + " · " + esc(sh.city) + " · " +
      esc(sh.verified ? t().verifiedTag : t().unverifiedTag) + "</p>" +
      "<p><b>" + esc(t().riskLabel) + ": " + pct1(p.risk) + "%</b> · " +
      esc(t().waitingDays(p.daysWaiting)) + "</p>" +
      progressBar(p) +
      "<p>" + esc(t().targetLabel) + ": <b>" +
      formatMoney(p.targetMinor, p.currency, lang) + "</b> · " +
      esc(t().raisedLabel) + ": " +
      formatMoney(p.raisedMinor, p.currency, lang) + " · " +
      esc(t().remainingLabel) + ": " +
      formatMoney(Math.max(0, p.targetMinor - p.raisedMinor),
        p.currency, lang) + "</p>" +
      "<p class='card-actions'><a class='btn primary-link' " +
      "href='#/checkout/" + p.id + "'>" + esc(t().sponsorBtn) +
      "</a> <a class='btn' href='#/campaign/" + p.id + "'>" +
      esc(t().shareBtn) + "</a></p></div></div>" +
      "<section class='card'><h3>" + esc(t().storyTitle) + "</h3><p>" +
      esc(p.story[lang]) + "</p><p class='hint'>" +
      esc(sh.story[lang]) + "</p></section>" +
      "<section class='card'><h3>" + esc(t().needTitle) + " (" +
      p.need.days + " " + (lang === "id" ? "hari" : "days") +
      ")</h3><p class='hint'>" + esc(t().illustrativeNote) +
      "</p><table><tbody>" + categoryRows(p) +
      "<tr><th>" + esc(t().targetLabel) + "</th><th class='num'>" +
      formatMoney(p.targetMinor, p.currency, lang) +
      "</th></tr></tbody></table>" +
      "<h3>" + esc(t().priorityTitle) + "</h3>" + priorityLine(p) +
      "<p class='hint'>" + esc(t().priorityExplain) + "</p>" +
      "<h3>" + esc(t().packagesTitle) + "</h3><ul>" +
      pkgs.map(function (pk) {
        return "<li>" + (lang === "id"
          ? "Makan & perawatan " + pk.days + " hari"
          : pk.days + " days of food & care") + ": <b>" +
          formatMoney(pk.minor, p.currency, lang) + "</b></li>";
      }).join("") + "</ul></section>";
  }
  function renderCheckout(el, id) {
    var p = platformPets().filter(function (x) { return x.id === id; })[0];
    if (!p) { renderExplore(el); return; }
    checkoutPetId = id;
    var remaining = Math.max(0, p.targetMinor - p.raisedMinor);
    var options = [7, 30].map(function (d) {
      return { label: (lang === "id" ? d + " hari" : d + " days"),
               minor: Math.min(remaining, p.need.dailyMinor * d) };
    }).concat([{ label: t().remainingLabel, minor: remaining }]);
    if (checkoutAmountMinor == null ||
        checkoutAmountMinor > remaining) {
      checkoutAmountMinor = options[0].minor;
    }
    el.innerHTML = simBanner() + "<h2>" + esc(t().checkoutTitle) +
      "</h2><p class='lead'>" + esc(t().checkoutLead) + "</p>" +
      "<section class='card'><h3>" + esc(t().checkoutFor(p.name)) +
      "</h3>" + progressBar(p) +
      "<fieldset><legend>" + esc(t().packagesTitle) + "</legend>" +
      options.map(function (o, i) {
        return "<label class='pkg'><input type='radio' name='co-pkg' " +
          "value='" + o.minor + "'" +
          (checkoutAmountMinor === o.minor ? " checked" : "") + "> " +
          "<span>" + esc(o.label) + "</span><span class='amt'>" +
          formatMoney(o.minor, p.currency, lang) + "</span></label>";
      }).join("") + "</fieldset>" +
      "<div class='field'><label for='co-amount'>" +
      esc(t().customAmount) + " (" + p.currency + ")</label>" +
      "<input id='co-amount' inputmode='decimal' value='" +
      (CURRENCIES[p.currency].decimals
        ? (checkoutAmountMinor / 100) : checkoutAmountMinor) +
      "' aria-describedby='co-err'><p class='err' id='co-err' " +
      "hidden></p></div>" +
      "<button type='button' class='primary' id='co-pay'>" +
      esc(t().paySimBtn) + "</button>" +
      "<div id='co-result' aria-live='polite'></div></section>";
    Array.prototype.forEach.call(
      document.querySelectorAll("input[name='co-pkg']"), function (r) {
        r.addEventListener("change", function () {
          checkoutAmountMinor = +r.value;
          $("co-amount").value = CURRENCIES[p.currency].decimals
            ? (checkoutAmountMinor / 100) : checkoutAmountMinor;
        });
      });
    $("co-pay").addEventListener("click", function () {
      var err = $("co-err");
      if (!clickLimiter.check(Date.now()).ok) {
        err.textContent = t().errRate; err.hidden = false; return;
      }
      var amount = parseMoneyMinor($("co-amount").value, p.currency);
      if (amount === null) {
        err.textContent = t().errAmount; err.hidden = false; return;
      }
      var fresh = platformPets().filter(function (x) {
        return x.id === id;
      })[0];
      var res = simulateDonation(platformState, fresh, amount,
        Date.now(), shareSource);
      if (!res.ok) {
        err.textContent = res.error === "exceeds"
          ? t().errExceeds(formatMoney(res.remainingMinor,
              p.currency, lang))
          : res.error === "cap" ? t().errCap
          : res.error === "rate" ? t().errRate : t().errAmount;
        err.hidden = false;
        if (res.flags.length) {
          platformState.flags.push({ at: Date.now(), petId: id,
            flags: res.flags, simulation: true });
          saveState();
        }
        return;
      }
      err.hidden = true;
      platformState.donations.push(res.donation);
      platformState.conversions[shareSource] =
        (platformState.conversions[shareSource] || 0) + 1;
      if (res.flags.length) {
        platformState.flags.push({ at: Date.now(), petId: id,
          flags: res.flags, simulation: true });
      }
      checkoutAmountMinor = null;
      saveState();
      $("co-result").innerHTML = "<div class='receipt'><h3>" +
        esc(t().receiptTitle) + "</h3><p>" +
        esc(t().receiptBody(formatMoney(amount, p.currency, lang),
          p.name)) + "</p>" +
        (res.flags.length ? "<p class='warn'>" + esc(t().flagRapid) +
          "</p>" : "") +
        "<p><a class='btn' href='#/donor'>" + esc(t().navDonor) +
        "</a> <a class='btn' href='#/pet/" + p.id + "'>" +
        esc(t().profileBtn) + "</a></p></div>";
    });
  }
  function renderCampaign(el, id) {
    var p = platformPets().filter(function (x) { return x.id === id; })[0];
    if (!p) { renderExplore(el); return; }
    var base = location.href;
    var link = buildShareLink(base, p.id, "share");
    var wa = "https://wa.me/?text=" + encodeURIComponent(
      t().waText(p.name, pct0(p.risk)) + link);
    var visits = Object.keys(platformState.visits).reduce(function (s, k) {
      return s + platformState.visits[k];
    }, 0);
    var conv = Object.keys(platformState.conversions)
      .reduce(function (s, k) {
        return s + platformState.conversions[k];
      }, 0);
    el.innerHTML = simBanner() + "<h2>" + esc(t().campaignTitle) +
      " — " + esc(p.name) + "</h2><p class='lead'>" +
      esc(t().campaignLead) + "</p>" +
      "<section class='card'>" + petCard(p) +
      "<div class='field'><label for='share-link'>" +
      esc(t().shareLinkLabel) + "</label>" +
      "<input id='share-link' readonly value='" + esc(link) + "'></div>" +
      "<p><button type='button' class='primary' id='copy-link'>" +
      esc(t().copyBtn) + "</button> " +
      "<a class='btn' href='" + esc(wa) + "' target='_blank' " +
      "rel='noopener'>" + esc(t().waBtn) + "</a> " +
      "<span id='copied' aria-live='polite'></span></p></section>" +
      "<section class='card'><h3>" + esc(t().funnelTitle) + "</h3>" +
      "<ul><li>" + esc(t().funnelVisits) + ": <b>" + visits +
      "</b></li><li>" + esc(t().funnelCheckouts) + ": <b>" + conv +
      "</b></li></ul><p class='hint'>" + esc(t().funnelNote) +
      "</p></section>";
    $("copy-link").addEventListener("click", function () {
      var input = $("share-link");
      input.select();
      function done() { $("copied").textContent = t().copiedMsg; }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(input.value).then(done, done);
      } else {
        try { document.execCommand("copy"); } catch (e) {}
        done();
      }
    });
  }
  function renderShelter(el) {
    var sh = shelterById(shelterPickId) || SAMPLE_SHELTERS[0];
    var pets = platformPets().filter(function (p) {
      return p.shelterId === sh.id;
    });
    var raised = pets.reduce(function (s, p) {
      return s + p.raisedMinor;
    }, 0);
    var usage = {};
    pets.forEach(function (p) {
      Object.keys(p.need.categories).forEach(function (k) {
        var share = p.targetMinor > 0
          ? p.raisedMinor * p.need.categories[k] / p.targetMinor : 0;
        usage[k] = (usage[k] || 0) + Math.round(share);
      });
    });
    var entry = shelterCostEntry(sh, platformState.shelterCosts);
    var cur = entry.currency;
    var table = entry.table;
    var dec = CURRENCIES[cur].decimals;
    function major(minor) { return dec ? minor / 100 : minor; }
    var fields = [
      ["dailyFoodCat", t().costDailyFoodCat, table.dailyFood.cat],
      ["dailyFoodDog", t().costDailyFoodDog, table.dailyFood.dog],
      ["dailyOtherCat", t().costDailyOtherCat, table.dailyOther.cat],
      ["dailyOtherDog", t().costDailyOtherDog, table.dailyOther.dog],
      ["vaccine", t().costVaccine, table.vaccine],
      ["deworm", t().costDeworm, table.deworm],
      ["sterilCat", t().costSterilCat, table.sterilize.cat],
      ["sterilDog", t().costSterilDog, table.sterilize.dog],
      ["medMinor", t().costMedMinor, table.medicineDaily["2"]],
      ["medSerious", t().costMedSerious, table.medicineDaily["3"]],
    ];
    el.innerHTML = simBanner() + "<h2>" + esc(t().shelterTitle) +
      "</h2><p class='lead'>" + esc(t().shelterLead) + "</p>" +
      "<div class='field'><label for='sh-pick'>" + esc(t().shelterPick) +
      "</label><select id='sh-pick'>" +
      SAMPLE_SHELTERS.map(function (s) {
        return "<option value='" + s.id + "'" +
          (s.id === sh.id ? " selected" : "") + ">" + esc(s.name) +
          " (" + s.currency + ")</option>";
      }).join("") + "</select></div>" +
      "<section class='card'><h3>" + esc(sh.name) + "</h3>" +
      "<p class='hint'>" + esc(sh.city) + " · " +
      esc(sh.verified ? t().verifiedTag : t().unverifiedTag) + "</p>" +
      "<p>" + esc(sh.story[lang]) + "</p>" +
      "<p>" + esc(t().shelterRaised) + ": <b>" +
      formatMoney(raised, cur, lang) + "</b></p>" +
      "<h3>" + esc(t().usageTitle) + "</h3><table><tbody>" +
      Object.keys(usage).filter(function (k) { return usage[k] > 0; })
        .map(function (k) {
          var labels = { food: t().catFood, medicine: t().catMedicine,
            vaccine: t().catVaccine, deworm: t().catDeworm,
            sterilize: t().catSterilize, other: t().catOther };
          return "<tr><td>" + esc(labels[k]) +
            "</td><td class='num'>" +
            formatMoney(usage[k], cur, lang) + "</td></tr>";
        }).join("") + "</tbody></table><p class='hint'>" +
      esc(t().usageNote) + "</p></section>" +
      "<section><h3>" + esc(t().shelterPets) + "</h3>" +
      "<div class='pet-grid'>" + pets.map(petCard).join("") +
      "</div></section>" +
      "<section class='card'><h3>" + esc(t().costTableTitle) + " (" +
      cur + ")</h3><p class='hint'>" + esc(t().costTableLead) +
      "</p><p class='warn'>" + esc(t().illustrativeNote) +
      "</p><div class='field'><label for='sh-currency'>" +
      esc(t().currencyLabel) + "</label><select id='sh-currency'>" +
      Object.keys(CURRENCIES).map(function (code) {
        return "<option value='" + code + "'" +
          (code === entry.currency ? " selected" : "") + ">" + code +
          "</option>";
      }).join("") + "</select></div><div class='fields'>" +
      fields.map(function (f) {
        return "<div class='field'><label for='cost-" + f[0] + "'>" +
          esc(f[1]) + "</label><input id='cost-" + f[0] +
          "' inputmode='decimal' value='" + major(f[2]) + "'></div>";
      }).join("") + "</div>" +
      "<p><button type='button' class='primary' id='cost-save'>" +
      esc(t().saveCostsBtn) + "</button> " +
      "<button type='button' class='small' id='cost-reset'>" +
      esc(t().costsResetBtn) + "</button> " +
      "<span id='cost-msg' aria-live='polite'></span></p></section>";
    $("sh-pick").addEventListener("change", function () {
      shelterPickId = this.value; renderShelter(el);
    });
    $("sh-currency").addEventListener("change", function () {
      // Switching currency loads that country's illustrative default
      // table for THIS shelter only, never a converted symbol swap
      // and never another shelter's table.
      platformState.shelterCosts[sh.id] = { currency: this.value,
        table: JSON.parse(JSON.stringify(
          DEFAULT_COST_TABLES[this.value])) };
      saveState(); renderShelter(el);
    });
    $("cost-save").addEventListener("click", function () {
      function val(key) {
        var v = parseMoneyMinor($("cost-" + key).value, cur);
        return v === null || v < 0 ? null : v;
      }
      var vals = {};
      var bad = false;
      fields.forEach(function (f) {
        vals[f[0]] = val(f[0]);
        if (vals[f[0]] === null) bad = true;
      });
      if (bad) {
        $("cost-msg").textContent = t().errAmount; return;
      }
      platformState.shelterCosts[sh.id] = { currency: cur, table: {
        dailyFood: { cat: vals.dailyFoodCat, dog: vals.dailyFoodDog },
        dailyOther: { cat: vals.dailyOtherCat, dog: vals.dailyOtherDog },
        medicineDaily: { "1": 0, "2": vals.medMinor,
                         "3": vals.medSerious },
        vaccine: vals.vaccine, deworm: vals.deworm,
        sterilize: { cat: vals.sterilCat, dog: vals.sterilDog },
      } };
      saveState();
      renderShelter(el);
      var msg = $("cost-msg");
      if (msg) msg.textContent = t().costsSaved;
    });
    $("cost-reset").addEventListener("click", function () {
      delete platformState.shelterCosts[sh.id];
      saveState(); renderShelter(el);
    });
  }
  function renderDonor(el) {
    var pets = platformPets();
    var byId = {};
    pets.forEach(function (p) { byId[p.id] = p; });
    var totals = {}, days = 0, sponsored = {};
    platformState.donations.forEach(function (d) {
      totals[d.currency] = (totals[d.currency] || 0) + d.amountMinor;
      sponsored[d.petId] = true;
      var p = byId[d.petId];
      if (p && p.need.dailyMinor > 0) {
        days += Math.floor(d.amountMinor / p.need.dailyMinor);
      }
    });
    el.innerHTML = simBanner() + "<h2>" + esc(t().donorTitle) +
      "</h2><p class='lead'>" + esc(t().donorLead) + "</p>" +
      (platformState.donations.length
        ? "<section class='card'><p>" + esc(t().donorTotal) + ": <b>" +
          Object.keys(totals).map(function (cur) {
            return formatMoney(totals[cur], cur, lang);
          }).join(" · ") + "</b></p><p>" + esc(t().impactDays(days)) +
          "</p><h3>" + esc(t().donorPets) + "</h3><div class='pet-grid'>" +
          Object.keys(sponsored).map(function (id) {
            return byId[id] ? petCard(byId[id]) : "";
          }).join("") + "</div><h3>" + esc(t().donorHistory) +
          "</h3><ul>" +
          platformState.donations.slice().reverse().map(function (d) {
            var p = byId[d.petId];
            return "<li>" + new Date(d.at).toLocaleString(
              lang === "id" ? "id-ID" : "en-GB") + " — " +
              esc(p ? p.name : d.petId) + ": <b>" +
              formatMoney(d.amountMinor, d.currency, lang) +
              "</b> (" + esc(t().sampleTag) + ")</li>";
          }).join("") + "</ul></section>"
        : "<section class='card'><p>" + esc(t().donorEmpty) +
          "</p><p><a class='btn primary-link' href='#/explore'>" +
          esc(t().navExplore) + "</a></p></section>");
  }
  function renderImpact(el) {
    el.innerHTML = simBanner() + "<h2>" + esc(t().impactTitle) +
      "</h2><p class='lead'>" + esc(t().impactLead) + "</p>" +
      "<section class='card'><h3>" + esc(t().impactModelTitle) +
      "</h3><div id='impact-method'></div></section>" +
      "<section class='card'><h3>" + esc(t().impactCostTitle) +
      "</h3><p>" + esc(t().impactCostBody) + "</p><p class='hint'>" +
      esc(t().illustrativeNote) + "</p></section>" +
      "<section class='card'><h3>" + esc(t().impactAbuseTitle) +
      "</h3><p>" + esc(t().impactAbuseBody) + "</p></section>" +
      "<section class='card'><h3>" + esc(t().impactLimitsTitle) +
      "</h3><p>" + esc(t().impactLimitsBody) + "</p></section>";
    var src = $("method-body");
    if (src) $("impact-method").innerHTML = src.innerHTML;
  }
  function renderAdmin(el) {
    var decisions = platformState.admin.decisions || {};
    var hidden = platformState.admin.hiddenPets || [];
    el.innerHTML = simBanner() + "<h2>" + esc(t().adminTitle) +
      "</h2><p class='lead'>" + esc(t().adminLead) + "</p>" +
      "<section class='card'><h3>" + esc(t().adminVerifyTitle) +
      "</h3><ul class='admin-list'>" +
      SAMPLE_SHELTERS.map(function (sh) {
        var d = decisions[sh.id];
        var status = d === "approved" ? t().adminApproved
          : d === "rejected" ? t().adminRejected
          : sh.verified ? t().verifiedTag : t().adminPending;
        return "<li><b>" + esc(sh.name) + "</b> · " + esc(sh.city) +
          " — " + esc(status) +
          " <button type='button' class='small' data-approve='" +
          sh.id + "'>" + esc(t().adminApprove) + "</button> " +
          "<button type='button' class='small' data-reject='" + sh.id +
          "'>" + esc(t().adminReject) + "</button></li>";
      }).join("") + "</ul></section>" +
      "<section class='card'><h3>" + esc(t().adminFlagsTitle) +
      "</h3>" + (platformState.flags.length
        ? "<ul>" + platformState.flags.slice().reverse().map(function (f) {
            return "<li>" + new Date(f.at).toLocaleString(
              lang === "id" ? "id-ID" : "en-GB") + " — " +
              esc(f.petId) + ": " + esc((f.flags || []).join(", ")) +
              " (" + esc(t().sampleTag) + ")</li>";
          }).join("") + "</ul>"
        : "<p>" + esc(t().adminNoFlags) + "</p>") + "</section>" +
      "<section class='card'><h3>" + esc(t().adminModerationTitle) +
      "</h3><ul class='admin-list'>" +
      platformPets().map(function (p) {
        var isHidden = hidden.indexOf(p.id) >= 0;
        return "<li><b>" + esc(p.name) + "</b> (" +
          esc(shelterById(p.shelterId).name) + ")" +
          (isHidden ? " — " + esc(t().adminHidden) : "") +
          " <button type='button' class='small' data-toggle-pet='" +
          p.id + "'>" + esc(isHidden ? t().adminShow : t().adminHide) +
          "</button></li>";
      }).join("") + "</ul></section>";
    Array.prototype.forEach.call(
      el.querySelectorAll("[data-approve],[data-reject]"), function (b) {
        b.addEventListener("click", function () {
          var id = b.getAttribute("data-approve") ||
            b.getAttribute("data-reject");
          platformState.admin.decisions[id] =
            b.hasAttribute("data-approve") ? "approved" : "rejected";
          saveState(); renderAdmin(el);
        });
      });
    Array.prototype.forEach.call(
      el.querySelectorAll("[data-toggle-pet]"), function (b) {
        b.addEventListener("click", function () {
          var id = b.getAttribute("data-toggle-pet");
          var list = platformState.admin.hiddenPets;
          var i = list.indexOf(id);
          if (i >= 0) list.splice(i, 1); else list.push(id);
          saveState(); renderAdmin(el);
        });
      });
  }
  var VIEWS = ["home", "explore", "pet", "analysis", "checkout",
               "campaign", "shelter", "donor", "impact", "admin"];
  function currentRoute() {
    var h = location.hash || "#/home";
    var m = /^#\/([a-z]+)(?:\/([A-Za-z0-9-]+))?/.exec(h);
    if (!m || VIEWS.indexOf(m[1]) < 0) return { view: "home", id: null };
    return { view: m[1], id: m[2] || null };
  }
  function renderPlatform() {
    var route = currentRoute();
    VIEWS.forEach(function (v) {
      var el = $("view-" + v);
      if (el) el.hidden = v !== route.view;
    });
    Array.prototype.forEach.call(
      document.querySelectorAll("[data-nav]"), function (a) {
        if (a.getAttribute("data-nav") === route.view) {
          a.setAttribute("aria-current", "page");
        } else {
          a.removeAttribute("aria-current");
        }
      });
    var el = $("view-" + route.view);
    if (!el) return;
    if (route.view === "home") renderHome(el);
    else if (route.view === "explore") renderExplore(el);
    else if (route.view === "pet") renderPet(el, route.id);
    else if (route.view === "checkout") renderCheckout(el, route.id);
    else if (route.view === "campaign") renderCampaign(el, route.id);
    else if (route.view === "shelter") renderShelter(el);
    else if (route.view === "donor") renderDonor(el);
    else if (route.view === "impact") renderImpact(el);
    else if (route.view === "admin") renderAdmin(el);
    // analysis view is static DOM, already rendered by the 3-step code
  }

  var samples = [
    { name: "Milo", type: "dog", ageMonths: 48, gender: "male",
      maturitySize: 3, furLength: 1, vaccinated: "not-sure",
      dewormed: "not-sure", sterilized: "no", health: 2, quantity: 1,
      fee: 0, videoAmt: 0, photoAmt: 2, descriptionLen: 120, colorCount: 2,
      breedGroup: "mixed", state: 41326 },
    { name: "Sasa", type: "cat", ageMonths: 12, gender: "female",
      maturitySize: 1, furLength: 2, vaccinated: "yes", dewormed: "yes",
      sterilized: "yes", health: 1, quantity: 1, fee: 50, videoAmt: 1,
      photoAmt: 6, descriptionLen: 420, colorCount: 1,
      breedGroup: "domestic", state: 41401 },
    { name: "Bruno", type: "dog", ageMonths: 108, gender: "male",
      maturitySize: 2, furLength: 1, vaccinated: "yes", dewormed: "yes",
      sterilized: "yes", health: 3, quantity: 1, fee: 0, videoAmt: 0,
      photoAmt: 1, descriptionLen: 60, colorCount: 1,
      breedGroup: "mixed", state: 41327 },
  ];
  if (!restoreState()) {
    samples.forEach(function (p) { queue.push(assess(p, true)); });
  }
  current = queue[0] || assess(samples[0], true);
  // Share-to-sponsor landing: ?pet=<id>&ref=<source> records a local
  // visit (engagement only, never funds) and opens that pet.
  var langParam = /[?&]lang=(en|id)\b/.exec(location.search);
  if (langParam) lang = langParam[1];
  var share = parseShareParams(location.search, location.hash);
  shareSource = share.ref;
  if (share.pet && SAMPLE_PETS.some(function (p) {
        return p.id === share.pet;
      })) {
    platformState.visits[shareSource] =
      (platformState.visits[shareSource] || 0) + 1;
    if (!/^#\//.test(location.hash)) {
      location.hash = "#/pet/" + share.pet;
    }
    saveState();
  }
  window.addEventListener("hashchange", function () {
    renderPlatform();
    var main = $("main");
    if (main) main.scrollIntoView();
  });
  var rankSel = $("rank-mode");
  if (rankSel) rankSel.addEventListener("change", renderQueue);
  applyLanguage();
})(typeof window !== "undefined" ? window : globalThis);
