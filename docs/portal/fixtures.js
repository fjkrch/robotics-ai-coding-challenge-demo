// Entirely fictional data. No participant policies or recordings are loaded.
(function (root) {
  'use strict';
  const engine = typeof module === 'object' && module.exports ? require('./scoring.js') : root.G1Scoring;
  const { environments, starts } = engine;
  const teams = [
    { name: 'Orchid', id: 'orchid-03', base: 0.11, early: { 9: 0.68, 11: 0.48, 14: 0.76, 23: 0.52 } },
    { name: 'Jasmine', id: 'jasmine-02', base: 0.16, early: { 7: 0.61, 8: 0.48, 10: 0.32, 13: 0.56, 14: 0.41, 19: 0.7, 21: 0.85, 22: 0.62 } },
    { name: 'Lotus', id: 'lotus-01', base: 0.09, early: { 10: 0.76 } }
  ];

  function measurements(team) {
    return environments.flatMap((environment, r) => starts.map((start, c) => {
      const i = r * starts.length + c;
      const difficulty = [0, 0.07, 0.12, 0.08, 0.035, 0.055][r];
      const completion = team.early[i] ?? 1;
      const loss = team.base + difficulty + [0, 0.035, 0.01, 0.06][c] + (1 - completion) / 4;
      const round = n => Math.round(n * 10) / 10;
      return {
        environment, start, completion,
        jointDeg: round(5 + 24 * loss + (r === 4 ? 1 : 0) + (r === 5 ? 2 : 0)),
        tiltDeg: round(4 + 19 * loss + (r === 3 ? 5 : 0)),
        mismatch: round(60 * loss + (r === 2 ? 4 : 0)),
        slip: round(3 + 10 * loss + (r === 1 || r === 2 ? 3 : 0))
      };
    }));
  }
  const examples = teams.map(t => ({ name: t.name, id: t.id, trials: measurements(t) }));
  if (typeof module === 'object' && module.exports) module.exports = examples;
  else root.G1Examples = examples;
})(globalThis);
