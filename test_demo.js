// Node tests for the demo's pure core: node test_demo.js
// Covers the same-name / unnamed allocation bug, the budget invariant,
// the days-formula fallback, and EN/ID string parity.
"use strict";
const assert = require("assert");
const app = require("./app.js");

function item(id, name, risk, totalSen, dailySen, days) {
  return { id, name, risk,
           need: { totalSen, dailySen, expectedDays: days } };
}

// Two pets with the SAME name must each get their own allocation.
{
  const q = [item("a1", "Milo", 0.9, 10000, 1000, 10),
             item("a2", "Milo", 0.8, 10000, 1000, 10)];
  const r = app.allocateBudget(q, 15000);
  assert.strictEqual(r.plan.length, 2);
  const byId = Object.fromEntries(r.plan.map(p => [p.id, p.sen]));
  assert.strictEqual(byId.a1, 10000); // highest risk funded in full
  assert.strictEqual(byId.a2, 5000);  // remainder, not overwritten
  assert.strictEqual(r.allocatedSen + r.unspentSen, 15000);
}

// Two UNNAMED pets (name "") likewise.
{
  const q = [item("u1", "", 0.7, 8000, 800, 10),
             item("u2", "", 0.6, 8000, 800, 10)];
  const r = app.allocateBudget(q, 10000);
  assert.strictEqual(r.plan.length, 2);
  const byId = Object.fromEntries(r.plan.map(p => [p.id, p.sen]));
  assert.strictEqual(byId.u1, 8000);
  assert.strictEqual(byId.u2, 2000);
  assert.strictEqual(r.allocatedSen + r.unspentSen, 10000);
}

// Mixed duplicates + invariant at the standard budgets (sen).
{
  const q = [item("x1", "Sasa", 0.95, 93600, 1200, 64),
             item("x2", "Sasa", 0.5, 45000, 600, 50),
             item("x3", "", 0.5, 45000, 600, 50),
             item("x4", "", 0.2, 20000, 500, 30)];
  for (const rm of [0, 5, 123.45, 150, 100000]) {
    const budget = Math.round(rm * 100);
    const r = app.allocateBudget(q, budget);
    assert.strictEqual(r.allocatedSen + r.unspentSen, budget, "RM " + rm);
    const ids = r.plan.map(p => p.id);
    assert.strictEqual(new Set(ids).size, ids.length, "unique ids RM " + rm);
    assert.strictEqual(r.plan.reduce((s, p) => s + p.sen, 0),
                       r.allocatedSen);
  }
  // Equal risk + equal name: id breaks the tie deterministically.
  const tie = app.allocateBudget(
    [item("b2", "Sasa", 0.5, 1000, 100, 10),
     item("b1", "Sasa", 0.5, 1000, 100, 10)], 1000);
  assert.strictEqual(tie.plan[0].id, "b1");
}

// makeId uniqueness.
{
  const ids = new Set(Array.from({ length: 1000 }, () => app.makeId()));
  assert.strictEqual(ids.size, 1000);
}

// Days formula fallback matches the model: 12 + 82 * risk.
assert.strictEqual(app.expectedDays(0, null), 12);
assert.strictEqual(app.expectedDays(1, null), 94);
assert.strictEqual(app.expectedDays(0.5, null), 53);

// i18n parity: identical key sets, same value types.
{
  const en = app.STRINGS.en, id = app.STRINGS.id;
  assert.deepStrictEqual(Object.keys(en).sort(), Object.keys(id).sort());
  for (const k of Object.keys(en)) {
    assert.strictEqual(typeof en[k], typeof id[k], k);
  }
}

// Locale number display: EN dot decimals / ID comma decimals,
// thousands separators swapped; money parsing accepts both separators.
{
  assert.strictEqual(app.formatRM(123456, "en"), "RM 1,234.56");
  assert.strictEqual(app.formatRM(123456, "id"), "RM 1.234,56");
  assert.strictEqual(app.formatRM(600, "id"), "RM 6,00");
  assert.strictEqual(app.formatDecimal(0.6718, "en", 4), "0.6718");
  assert.strictEqual(app.formatDecimal(0.6718, "id", 4), "0,6718");
  assert.strictEqual(app.formatDecimal(0.5, "id", 2), "0,50");
  assert.strictEqual(app.formatInt(14993, "en"), "14,993");
  assert.strictEqual(app.formatInt(14993, "id"), "14.993");
  assert.strictEqual(app.formatTrim(0.8, "id", 2), "0,8");
  assert.strictEqual(app.parseMoneySen("150.50"), 15050);
  assert.strictEqual(app.parseMoneySen("150,50"), 15050);
  assert.ok(app.STRINGS.id.riskWarn(0.6718, 62).includes("0,6718"));
  assert.ok(!app.STRINGS.id.riskWarn(0.6718, 62).includes("0.6718"));
}

// v4 ensemble: 60 features, breed/state form fields, unknown defaults
// are neutral fractions (not purebred/Selangor), risk in (0,1), and a
// mixed-breed dog scores higher than an otherwise identical purebred.
{
  global.window = {};
  require("./model.js");
  const model = global.window.SPONSOR_MODEL;
  assert.strictEqual(model.features.length, 60);
  assert.strictEqual(model.trees.length, 500);
  const base = { name: "Milo", type: "dog", ageMonths: 48,
    gender: "male", maturitySize: 3, furLength: 1,
    vaccinated: "not-sure", dewormed: "not-sure", sterilized: "no",
    health: 2, quantity: 1, fee: 0, videoAmt: 0, photoAmt: 2,
    descriptionLen: 120, colorCount: 2 };
  const mixed = app.predictRisk(
    { ...base, breedGroup: "mixed", state: 41326 }, model);
  const pure = app.predictRisk(
    { ...base, breedGroup: "pure", state: 41326 }, model);
  const unknown = app.predictRisk(
    { ...base, breedGroup: "unknown", state: "unknown" }, model);
  assert.strictEqual(app.featurise(base, model).length, 60);
  assert.ok(mixed > pure, "mixed-breed dog risk > purebred");
  assert.ok(unknown > 0 && unknown < 1);
  assert.ok(Math.abs(mixed - 0.800468) < 1e-5, "JS/Python parity pin");
  const v = app.validatePet({ name: "A", type: "cat", age: "3",
    gender: "female", size: "2", fur: "1", vaccinated: "yes",
    dewormed: "yes", sterilized: "no", health: "1", quantity: "1",
    fee: "0", video: "0", photo: "2", colors: "2", desc: "hi",
    breedGroup: "domestic", state: "41401" });
  assert.ok(v.ok && v.pet.breedGroup === "domestic" &&
            v.pet.state === 41401);
  const v2 = app.validatePet({ name: "", type: "dog", age: "3",
    gender: "male", size: "2", fur: "1", vaccinated: "yes",
    dewormed: "yes", sterilized: "no", health: "1", quantity: "1",
    fee: "0", video: "0", photo: "2", colors: "2", desc: "",
    breedGroup: "bogus", state: "bogus" });
  assert.ok(v2.ok && v2.pet.breedGroup === "unknown" &&
            v2.pet.state === "unknown");
}

console.log("test_demo.js: all assertions passed");

// ---- platform simulation layer ----
{
  global.window = {};
  delete require.cache[require.resolve("./model.js")];
  require("./model.js");
  const model = global.window.SPONSOR_MODEL;
  const pets = app.computeSamplePets(model);
  assert.strictEqual(pets.length, 12);
  assert.strictEqual(app.SAMPLE_SHELTERS.length, 3);
  for (const p of pets) {
    assert.ok(p.risk > 0 && p.risk < 1, p.name + " risk");
    const catSum = Object.values(p.need.categories)
      .reduce((s, v) => s + v, 0);
    assert.strictEqual(catSum, p.targetMinor, p.name + " categories sum");
    assert.ok(p.raisedMinor <= p.targetMinor);
    assert.strictEqual(p.sample, true);
  }
  // Multi-currency formatting/parsing (IDR whole rupiah, others sen).
  assert.strictEqual(app.formatMoney(2640000, "IDR", "id"),
                     "Rp 2.640.000");
  assert.strictEqual(app.formatMoney(60000, "SGD", "en"), "S$ 600.00");
  assert.strictEqual(app.formatMoney(123456, "USD", "id"),
                     "US$ 1.234,56");
  assert.strictEqual(app.parseMoneyMinor("50000", "IDR"), 50000);
  assert.strictEqual(app.parseMoneyMinor("50.5", "IDR"), null);
  assert.strictEqual(app.parseMoneyMinor("50,50", "MYR"), 5050);
  // Cost tables are per-country prices, not symbol swaps.
  assert.notStrictEqual(app.DEFAULT_COST_TABLES.IDR.vaccine,
                        app.DEFAULT_COST_TABLES.MYR.vaccine);

  // Ranking modes: risk default, priority formula, waiting.
  const items = [
    { id: "a", name: "A", risk: 0.9, daysWaiting: 0,
      targetMinor: 1000, raisedMinor: 900 },
    { id: "b", name: "B", risk: 0.8, daysWaiting: 90,
      targetMinor: 1000, raisedMinor: 0 },
    { id: "c", name: "C", risk: 0.5, daysWaiting: 200,
      targetMinor: 1000, raisedMinor: 0 },
  ];
  assert.strictEqual(app.rankPets(items, "risk")[0].id, "a");
  assert.strictEqual(app.rankPets(items, "waiting")[0].id, "c");
  const pr = app.priorityScore(items[1]);
  assert.ok(Math.abs(pr.score - (0.8 * 0.8 + 0.1 + 0.1)) < 1e-9);
  assert.strictEqual(app.rankPets(items, "priority")[0].id, "b");
  // Allocation invariant + cap at unfunded remainder in every mode.
  for (const mode of ["risk", "priority", "waiting"]) {
    const r = app.allocateBudgetMode(items, 1500, mode);
    assert.strictEqual(r.allocatedMinor + r.unspentMinor, 1500, mode);
    for (const plan of r.plan) {
      const it = items.find(x => x.id === plan.id);
      assert.ok(plan.minor <= it.targetMinor - it.raisedMinor);
    }
  }

  // Share links round-trip; ref sanitised; engagement != funds.
  const link = app.buildShareLink("https://x.test/app?old=1#/explore",
                                  "pet-milo", "WhatsApp!!");
  assert.strictEqual(link,
    "https://x.test/app?pet=pet-milo&ref=whatsapp#/pet/pet-milo");
  const parsed = app.parseShareParams("?pet=pet-milo&ref=wa",
                                      "#/pet/pet-milo");
  assert.deepStrictEqual(parsed, { pet: "pet-milo", ref: "wa" });
  assert.strictEqual(app.parseShareParams("", "#/explore").pet, null);

  // Anti-abuse: rate limiter, caps, rapid-repeat flag + block.
  const rl = app.createRateLimiter(3, 1000);
  assert.ok(rl.check(0).ok && rl.check(1).ok && rl.check(2).ok);
  assert.ok(!rl.check(3).ok);
  assert.ok(rl.check(1001).ok);
  const pet = pets[0];
  const state = app.defaultPlatformState();
  assert.strictEqual(app.simulateDonation(state, pet, 0, 0, "x").error,
                     "amount");
  assert.strictEqual(app.simulateDonation(
    state, pet, pet.targetMinor, 0, "x").error, "exceeds");
  let now = 100000;
  for (let i = 0; i < 5; i++) {
    const r = app.simulateDonation(state, pet, 100, now + i, "test");
    assert.ok(r.ok, "donation " + i);
    assert.strictEqual(r.donation.simulation, true);
    state.donations.push(r.donation);
    if (i >= 3) assert.ok(r.flags.includes("rapid-repeat"));
  }
  assert.strictEqual(app.simulateDonation(state, pet, 100, now + 9,
                                          "test").error, "rate");

  // Storage migration: v1 queue preserved, v2 round-trips, junk null.
  const v1 = { v: 1, budget: "200",
               queue: [{ id: "pet-1", sample: true, pet: {} }] };
  const migrated = app.migrateState(v1);
  assert.strictEqual(migrated.v, 2);
  assert.strictEqual(migrated.queue.length, 1);
  assert.strictEqual(migrated.budget, "200");
  assert.deepStrictEqual(migrated.donations, []);
  assert.strictEqual(app.migrateState(null), null);
  assert.strictEqual(app.migrateState({ v: 99 }), null);
  assert.strictEqual(app.migrateState("junk"), null);
  const v2 = app.migrateState({ ...app.defaultPlatformState(),
    donations: [{ id: "d1" }] });
  assert.strictEqual(v2.donations.length, 1);

  // Per-shelter cost tables: editing one shelter never changes
  // another, even when both use the same currency.
  const customIdr = JSON.parse(JSON.stringify(
    app.DEFAULT_COST_TABLES.IDR));
  customIdr.vaccine = 999000;
  const perShelter = {
    "sh-harapan": { currency: "IDR", table: customIdr },
    "sh-ceria": { currency: "IDR" },
  };
  const pets2 = app.computeSamplePets(model, perShelter);
  const harapanPet = pets2.find(x => x.shelterId === "sh-harapan" &&
    x.pet.vaccinated !== "yes");
  const ceriaPet = pets2.find(x => x.shelterId === "sh-ceria" &&
    x.pet.vaccinated !== "yes");
  assert.strictEqual(harapanPet.currency, "IDR");
  assert.strictEqual(harapanPet.need.categories.vaccine, 999000);
  assert.strictEqual(ceriaPet.currency, "IDR");
  assert.strictEqual(ceriaPet.need.categories.vaccine,
                     app.DEFAULT_COST_TABLES.IDR.vaccine);
  // Untouched shelter keeps its own default currency/table.
  const harbourPet = pets2.find(x => x.shelterId === "sh-harbour");
  assert.strictEqual(harbourPet.currency, "SGD");

  // Legacy per-currency storage migrates to per-shelterId entries.
  const legacy = app.migrateState({ ...app.defaultPlatformState(),
    shelterCosts: { MYR: customIdr } });
  assert.deepStrictEqual(Object.keys(legacy.shelterCosts),
                         ["sh-harapan"]);
  assert.strictEqual(legacy.shelterCosts["sh-harapan"].currency, "MYR");
  assert.strictEqual(
    legacy.shelterCosts["sh-harapan"].table.vaccine, 999000);
  // New-format entries survive migration unchanged in shape.
  const modern = app.migrateState({ ...app.defaultPlatformState(),
    shelterCosts: perShelter });
  assert.strictEqual(modern.shelterCosts["sh-harapan"].currency, "IDR");
  assert.strictEqual(
    modern.shelterCosts["sh-harapan"].table.vaccine, 999000);

  // Currency switch loads that currency's illustrative default table
  // for that shelter only -- never a symbol swap on the old numbers,
  // never another shelter's table. (The dashboard change handler
  // assigns exactly this entry; verified live in headless Chromium,
  // see TEST_REPORT.md.)
  const switched = {
    "sh-harapan": { currency: "IDR",
      table: JSON.parse(JSON.stringify(app.DEFAULT_COST_TABLES.IDR)) },
  };
  const pets3 = app.computeSamplePets(model, switched);
  const switchedPet = pets3.find(x => x.shelterId === "sh-harapan" &&
    x.pet.vaccinated !== "yes");
  assert.strictEqual(switchedPet.currency, "IDR");
  assert.strictEqual(switchedPet.need.categories.vaccine,
                     app.DEFAULT_COST_TABLES.IDR.vaccine);
  assert.notStrictEqual(switchedPet.need.categories.vaccine,
                        app.DEFAULT_COST_TABLES.MYR.vaccine);
  const ceriaAfter = pets3.find(x => x.shelterId === "sh-ceria" &&
    x.pet.vaccinated !== "yes");
  assert.strictEqual(ceriaAfter.need.categories.vaccine,
                     app.DEFAULT_COST_TABLES.IDR.vaccine);
  const harbourAfter = pets3.find(x => x.shelterId === "sh-harbour");
  assert.strictEqual(harbourAfter.currency, "SGD");

  // Honest labels: simulated verification + illustrative estimates.
  assert.ok(app.STRINGS.en.verifiedTag.includes("Simulated verification"));
  assert.ok(app.STRINGS.id.verifiedTag.includes("Verifikasi simulasi"));
  assert.ok(app.STRINGS.en.illustrativeNote
    .startsWith("Illustrative planning estimates"));
  assert.ok(app.STRINGS.id.illustrativeNote
    .startsWith("Estimasi perencanaan ilustratif"));
}
