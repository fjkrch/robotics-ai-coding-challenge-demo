'use strict';

const { criteria, starts, environments, evaluate } = window.G1Scoring;
const teams = window.G1Examples;
const el = id => document.getElementById(id);
const make = (tag, str) => {
  const item = document.createElement(tag);
  if (str != null) item.textContent = str;
  return item;
};
let current;
let selected = 9;

for (const [i, team] of teams.entries()) el('team').add(new Option(team.name, String(i)));
for (const name of starts) {
  const cell = make('th', name);
  cell.scope = 'col';
  el('columns').append(cell);
}
for (const c of criteria) {
  const rule = c.key === 'continuity' ? 'fraction completed' : 'full credit through ' + c.full + c.unit + ', zero at ' + c.limit + c.unit;
  el('limits').append(make('li', c.label + ' · ' + c.weight + ' points · ' + rule));
}

function showTrial(i) {
  selected = i;
  const t = current.grid[i];
  const stopped = t.completion < 1;
  el('grid').querySelectorAll('button').forEach((btn, j) => btn.setAttribute('aria-pressed', String(i === j)));
  el('run').textContent = 'TRIAL ' + String(i + 1).padStart(2, '0') + ' / 24';
  el('selection').textContent = t.environment + ' · ' + t.start;
  el('score').textContent = t.score.toFixed(2);
  el('finish').textContent = stopped ? 'Stopped at ' + Math.round(t.completion * 100) + '%' : 'Completed';
  el('finish').className = stopped ? 'early' : '';
  el('parts').replaceChildren();
  for (const part of t.parts) {
    const label = make('div');
    label.className = 'metric';
    label.append(make('span', part.label), make('small', part.value + part.unit),
      make('b', part.credit.toFixed(1) + ' / ' + part.weight));
    const bar = make('progress');
    bar.max = part.weight;
    bar.value = part.credit;
    bar.setAttribute('aria-label', part.label + ' points');
    el('parts').append(label, bar);
  }
}

function render() {
  const team = teams[Number(el('team').value)];
  current = evaluate(team.trials);
  el('mean').textContent = current.mean.toFixed(2);
  el('done').textContent = current.finished;
  el('stops').textContent = current.grid.length - current.finished;
  el('gate').textContent = current.finished >= 18 ? 'Met' : 'Below';
  el('gate').className = current.finished >= 18 ? '' : 'early';
  el('grid').replaceChildren();
  for (const [r, name] of environments.entries()) {
    const row = make('tr');
    const heading = make('th', name);
    heading.scope = 'row';
    row.append(heading);
    for (const c of starts.keys()) {
      const i = r * starts.length + c;
      const trial = current.grid[i];
      const cell = make('td');
      const stopped = trial.completion < 1;
      const btn = make('button', trial.score.toFixed(1) + (stopped ? ' ×' : ''));
      btn.type = 'button';
      btn.className = trial.score < 55 ? 'q1' : trial.score < 75 ? 'q2' : trial.score < 85 ? 'q3' : 'q4';
      btn.setAttribute('aria-label', [name, trial.start, trial.score.toFixed(2), stopped ? 'early stop' : 'completed'].join(', '));
      btn.addEventListener('click', () => showTrial(i));
      cell.append(btn);
      row.append(cell);
    }
    el('grid').append(row);
  }
  showTrial(selected);
}

function download() {
  const team = teams[Number(el('team').value)];
  const rows = [['synthetic_team', 'environment', 'start', 'completion', ...criteria.map(p => p.key),
    ...criteria.map(p => p.key + '_points'), 'score']];
  for (const t of current.grid) {
    rows.push([team.name, t.environment, t.start, t.completion, ...t.parts.map(p => p.value),
      ...t.parts.map(p => p.credit.toFixed(4)), t.score.toFixed(4)]);
  }
  const csv = rows.map(row => row.join(',')).join('\r\n') + '\r\n';
  const a = make('a');
  a.href = URL.createObjectURL(new Blob([csv], {type: 'text/csv;charset=utf-8'}));
  a.download = 'g1-demo-' + team.id + '.csv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}

el('team').addEventListener('change', render);
el('export').addEventListener('click', download);
render();

const player = document.querySelector('video');
const switches = document.querySelectorAll('[data-film]');
const descriptions = [
  el('caption').textContent,
  'Watch the simulated G1 hold its starting pose for four seconds, then follow the reference motion.',
  'This replay covers one starting pose in six environments. Watch the push arrows and compare when each run stops.'
];
switches.forEach((btn, i) => btn.addEventListener('click', () => {
  switches.forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
  player.removeAttribute('poster');
  player.src = '../demos/street-' + btn.dataset.film + '.mp4';
  player.setAttribute('aria-label', btn.textContent);
  el('caption').textContent = descriptions[i];
  player.play().catch(() => { /* Native controls remain available. */ });
}));
