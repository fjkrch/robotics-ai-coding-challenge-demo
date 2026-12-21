// Small browser illustration of the practice rubric in source/kit/runner-R1.py.
// Each sample supplies constant errors for the completed portion of the clip.
// Official evaluation uses per-frame traces and a separate scoring engine.
(function (root) {
  'use strict';

  const environments = ['Flat floor', 'Rough terrain A', 'Rough terrain B', 'Push', 'Sensor bias', 'Sensor delay'];
  const starts = ['Standing', 'Pose 1', 'Pose 2', 'Pose 3'];
  // The demo assumes constant stance coverage and no missing support for the
  // slip calculation. The actual runner examines each foot and each frame.
  const criteria = [
    { key: 'jointDeg', label: 'Joint tracking', unit: '°', full: 5, limit: 25, weight: 45 },
    { key: 'continuity', label: 'Continuity', unit: '%', weight: 20 },
    { key: 'tiltDeg', label: 'Torso alignment', unit: '°', full: 5, limit: 25, weight: 15 },
    { key: 'mismatch', label: 'Foot contact error', unit: '%', full: 0, limit: 100, weight: 10 },
    { key: 'slip', label: 'Foot slip', unit: ' cm/s', full: 3, limit: 15, weight: 10 }
  ];

  function boundedNumber(n, name, max = Infinity) {
    if (!Number.isFinite(n) || n < 0 || n > max) throw new RangeError('Invalid ' + name);
    return n;
  }

  function scoreTrial(trial) {
    const fraction = boundedNumber(trial.completion, 'completion fraction', 1);
    const parts = criteria.map(c => {
      if (c.key === 'continuity') {
        return { ...c, value: Math.round(fraction * 100), credit: c.weight * fraction };
      }
      const value = boundedNumber(trial[c.key], c.key, c.key === 'mismatch' ? 100 : Infinity);
      const q = Math.max(0, Math.min(1, (c.limit - value) / (c.limit - c.full)));
      return { ...c, value, credit: c.weight * q * fraction };
    });
    return { ...trial, parts, score: parts.reduce((sum, p) => sum + p.credit, 0) };
  }

  // Require exactly one trial for each environment and start, independently
  // of input order. Compute the mean over all trials, including early stops.
  function evaluate(trials) {
    const count = environments.length * starts.length;
    if (!Array.isArray(trials) || trials.length !== count) throw new Error('Expected ' + count + ' trials');
    const grid = new Array(count);
    for (const trial of trials) {
      const row = environments.indexOf(trial.environment);
      const col = starts.indexOf(trial.start);
      if (row < 0 || col < 0) throw new Error('Unknown environment or starting pose');
      const i = row * starts.length + col;
      if (grid[i]) throw new Error('Duplicate trial');
      grid[i] = scoreTrial(trial);
    }
    const finished = grid.filter(t => t.completion === 1).length;
    const mean = grid.reduce((sum, t) => sum + t.score, 0) / count;
    return { grid, finished, mean };
  }

  const api = { criteria, environments, starts, scoreTrial, evaluate };
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.G1Scoring = api;
})(globalThis);
