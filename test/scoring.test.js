const test = require('node:test');
const assert = require('node:assert/strict');
const { scoreTrial, evaluate } = require('../docs/portal/scoring.js');
const samples = require('../docs/portal/fixtures.js');
const perfect = { completion: 1, jointDeg: 5, tiltDeg: 4, slip: 3, mismatch: 0 };
const rows = samples[0].trials;

test('full credit and a mid-routine stop', () => {
  assert.equal(scoreTrial(perfect).score, 100);
  assert.equal(scoreTrial({ ...perfect, completion: 0.5 }).score, 50);
  assert.equal(scoreTrial({ ...perfect, completion: 0 }).score, 0);
});
test('partial joint credit, clipped limits and contact mismatch', () => {
  assert.equal(scoreTrial({ ...perfect, jointDeg: 15 }).score, 77.5);
  assert.equal(scoreTrial({ ...perfect, jointDeg: 45, mismatch: 100 }).score, 45);
  assert.equal(scoreTrial({ ...perfect, slip: 9, tiltDeg: 15 }).score, 87.5);
});
test('reject impossible telemetry', () => {
  for (const bad of [{completion: 1.1}, {slip: -2}, {mismatch: 101}, {jointDeg: NaN}, {tiltDeg: Infinity}]) {
    assert.throws(() => scoreTrial({ ...perfect, ...bad }), RangeError);
  }
});
test('validate all 24 combinations independently of row order', () => {
  assert.deepEqual(evaluate([...rows].reverse()), evaluate(rows));
  assert.throws(() => evaluate(rows.slice(1)), /Expected/);
  assert.throws(() => evaluate([...rows.slice(1), rows[1]]), /Duplicate/);
  assert.throws(() => evaluate([...rows.slice(1), {...rows[0], start: 'Unknown'}]), /Unknown/);
});
test('keep unfinished runs in the denominator', () => {
  const data = rows.map((row, i) => ({ ...row, ...perfect, completion: i < 18 ? 1 : 0 }));
  assert.equal(evaluate(data).mean, 75);
  assert.equal(evaluate(data).finished, 18);
});
test('sample teams exercise both sides of the completion threshold', () => {
  assert.deepEqual(samples.map(t => evaluate(t.trials).finished), [20, 16, 23]);
});
