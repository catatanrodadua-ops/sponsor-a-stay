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

console.log("test_demo.js: all assertions passed");
