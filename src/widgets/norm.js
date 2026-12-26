import { h, segmented, slider, widgetShell, mulberry32, randnFactory, fmt, diverge, onThemeChange } from './util.js';

export function initNormCompare(el) {
  const body = widgetShell(el, {
    tag: 'Mini lab',
    title: 'BatchNorm vs. LayerNorm: sütun mu, satır mı?',
    hint: 'Satırlar batch içindeki örnekler (token\'lar), sütunlar feature\'lardır. BatchNorm her sütunu batch boyunca, LayerNorm her satırı kendi içinde normalize eder. Bir hücreye tıklayarak hangi değerlerle birlikte normalize edildiğini görün.',
  });
  const R = 6;
  const C = 8;
  const state = { mode: 'ln', sel: [1, 2], seed: 3 };
  const seg = segmented(
    [
      ['bn', 'BatchNorm · sütun (dim=0)'],
      ['ln', 'LayerNorm · satır (dim=1)'],
    ],
    state.mode,
    (v) => ((state.mode = v), render())
  );
  const shuffle = h('button', { type: 'button', class: 'btn', onclick: () => ((state.seed += 1), render()) }, '🎲 yeni batch');
  const view = h('div');
  body.append(h('div', { class: 'controls' }, seg, shuffle), view);

  function grid(M, title, focus) {
    const maxAbs = Math.max(...M.flat().map(Math.abs));
    const g = h('div', { class: 'norm-grid', style: { gridTemplateColumns: `repeat(${C}, auto)` } });
    M.forEach((row, i) =>
      row.forEach((v, j) => {
        const c = h('div', { class: `m${focus(i, j) ? ' focus' : ''}`, style: { background: diverge(v, maxAbs), cursor: 'pointer' } }, fmt(v, 1));
        c.addEventListener('click', () => ((state.sel = [i, j]), render()));
        g.appendChild(c);
      })
    );
    return h('div', {}, h('div', { class: 'mono muted', style: { fontSize: '12px', marginBottom: '4px' } }, title), h('div', { class: 'matrix-wrap' }, g));
  }

  function render() {
    const randn = randnFactory(mulberry32(state.seed));
    const X = Array.from({ length: R }, (_, i) => Array.from({ length: C }, (_, j) => randn() * (1 + j * 0.35) + (j - 3) * 0.8 + i * 0.3));
    const norm = (arr) => {
      const m = arr.reduce((a, b) => a + b, 0) / arr.length;
      const s = Math.sqrt(arr.reduce((a, b) => a + (b - m) ** 2, 0) / arr.length + 1e-5);
      return { m, s, out: arr.map((v) => (v - m) / s) };
    };
    let Y;
    if (state.mode === 'ln') Y = X.map((r) => norm(r).out);
    else {
      Y = X.map((r) => [...r]);
      for (let j = 0; j < C; j++) {
        const col = norm(X.map((r) => r[j])).out;
        col.forEach((v, i) => (Y[i][j] = v));
      }
    }
    const [si, sj] = state.sel;
    const focus = state.mode === 'ln' ? (i) => i === si : (_, j) => j === sj;
    const group = state.mode === 'ln' ? Y[si] : Y.map((r) => r[sj]);
    const gm = group.reduce((a, b) => a + b, 0) / group.length;
    const gs = Math.sqrt(group.reduce((a, b) => a + (b - gm) ** 2, 0) / group.length);
    view.replaceChildren(
      h('div', { class: 'matrix-row' }, grid(X, `x · (${R} örnek, ${C} feature)`, focus), h('span', { class: 'op' }, '→'), grid(Y, state.mode === 'ln' ? 'LayerNorm(x)' : 'BatchNorm(x)', focus)),
      h(
        'pre',
        { class: 'code-mini' },
        state.mode === 'ln'
          ? `xmean = x.mean(1, keepdim=True)   # her SATIR için\nsatır ${si}: ortalama = ${fmt(gm, 3)}, std = ${fmt(gs, 3)}\n→ batch'teki diğer örneklerden bağımsız; running buffer gerekmez, train/eval farkı yok.`
          : `xmean = x.mean(0, keepdim=True)   # her SÜTUN için (batch boyunca)\nsütun ${sj}: ortalama = ${fmt(gm, 3)}, std = ${fmt(gs, 3)}\n→ örnekler birbirine bağlanır; inference için running mean/var buffer'ları gerekir.`
      )
    );
  }
  onThemeChange(render);
  render();
}

export function initDropout(el) {
  const body = widgetShell(el, {
    tag: 'Mini lab',
    title: 'Dropout: her adımda farklı bir alt ağ',
    hint: 'Her forward pass\'te nöronların p oranı rastgele kapatılır. Eğitimde her adım farklı bir alt ağı eğitir; eval modunda tüm nöronlar açıktır.',
  });
  const N = 64;
  const state = { p: 0.2, train: true, step: 0, timer: null };
  const rng = mulberry32(2024);
  let mask = Array.from({ length: N }, () => true);
  const resample = () => {
    mask = Array.from({ length: N }, () => rng() >= state.p);
    state.step += 1;
  };
  const pSl = slider({ label: 'p (dropout)', min: 0, max: 0.9, step: 0.05, value: state.p, format: (v) => v.toFixed(2), onInput: (v) => ((state.p = v), resample(), render()) });
  const modeSeg = segmented(
    [
      [true, 'model.train()'],
      [false, 'model.eval()'],
    ],
    true,
    (v) => ((state.train = v), render())
  );
  const stepBtn = h('button', { type: 'button', class: 'btn primary', onclick: () => (resample(), render()) }, 'Yeni forward pass');
  const animBtn = h('button', { type: 'button', class: 'btn' }, '▶ Otomatik');
  animBtn.addEventListener('click', () => {
    if (state.timer) {
      clearInterval(state.timer);
      state.timer = null;
      animBtn.textContent = '▶ Otomatik';
    } else {
      state.timer = setInterval(() => {
        resample();
        render();
      }, 650);
      animBtn.textContent = '⏸ Durdur';
    }
  });
  const gridEl = h('div', { class: 'drop-grid', 'aria-hidden': 'true' });
  const cells = Array.from({ length: N }, () => h('i'));
  cells.forEach((c) => gridEl.appendChild(c));
  const stats = h('div', { class: 'stat-row' });
  body.append(h('div', { class: 'controls' }, modeSeg, pSl), h('div', { class: 'controls' }, stepBtn, animBtn), gridEl, stats);

  function render() {
    const active = state.train ? mask : mask.map(() => true);
    cells.forEach((c, i) => c.classList.toggle('off', !active[i]));
    const on = active.filter(Boolean).length;
    const stat = (k, v, s = '') => h('div', { class: 'stat' }, h('div', { class: 'k' }, k), h('div', { class: 'v' }, v, s ? h('small', {}, ` ${s}`) : null));
    stats.replaceChildren(
      stat('Aktif nöron', `${on}/${N}`),
      stat('Ölçek (eğitimde)', state.train ? `×${(1 / (1 - state.p)).toFixed(2)}` : '×1', '1/(1−p)'),
      stat('Forward pass', String(state.step)),
      stat('Mod', state.train ? 'train' : 'eval', state.train ? 'rastgele maske' : 'hepsi açık')
    );
  }
  resample();
  render();
}
