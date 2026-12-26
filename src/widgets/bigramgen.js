import { VOCAB, STOI, SHAKESPEARE, h, showChar, mulberry32, randnFactory, softmax, slider, segmented, widgetShell } from './util.js';

const V = VOCAB.length;

function buildModels() {
  const randn = randnFactory(mulberry32(1337));
  const random = Array.from({ length: V }, () => Array.from({ length: V }, () => randn()));
  const counts = Array.from({ length: V }, () => new Array(V).fill(1));
  const ids = [...SHAKESPEARE].map((c) => STOI[c]).filter((i) => i !== undefined);
  for (let i = 0; i + 1 < ids.length; i++) counts[ids[i]][ids[i + 1]] += 1;
  const trained = counts.map((row) => {
    const s = row.reduce((a, b) => a + b, 0);
    return row.map((c) => Math.log(c / s));
  });
  const loss = (logits) => {
    let total = 0;
    for (let i = 0; i + 1 < ids.length; i++) {
      const p = softmax(logits[ids[i]]);
      total -= Math.log(p[ids[i + 1]]);
    }
    return total / (ids.length - 1);
  };
  return { random, trained, lossRandom: loss(random), lossTrained: loss(trained) };
}

export function initBigramGen(el) {
  const body = widgetShell(el, {
    tag: 'Mini lab',
    title: 'generate() döngüsü: softmax → multinomial → cat',
    hint: "Eğitilmemiş (rastgele logits) ve küçük bir Shakespeare parçası üzerinde sayımla 'eğitilmiş' bigram tablosu arasında geçiş yapın. Her adımda yalnızca son karakterin satırı okunur, softmax ile olasılığa çevrilir ve bir karakter örneklenir.",
  });

  const models = buildModels();
  const rng = mulberry32(42);
  const state = { model: 'random', temp: 1, idx: [0], fresh: 0 };

  const modelSeg = segmented(
    [
      ['random', 'Eğitilmemiş'],
      ['trained', 'Eğitilmiş bigram'],
    ],
    state.model,
    (v) => {
      state.model = v;
      render();
    }
  );
  const tempSl = slider({ label: 'temperature', min: 0.2, max: 2, step: 0.1, value: 1, format: (v) => v.toFixed(1), onInput: (v) => ((state.temp = v), render()) });
  const stepBtn = h('button', { type: 'button', class: 'btn primary', onclick: () => step(1) }, '1 adım');
  const runBtn = h('button', { type: 'button', class: 'btn', onclick: () => step(80) }, '80 token üret');
  const resetBtn = h('button', { type: 'button', class: 'btn', onclick: () => ((state.idx = [0]), (state.fresh = 0), render()) }, 'Sıfırla');

  const out = h('div', { class: 'gen-out', 'aria-live': 'polite' });
  const barsEl = h('div', { class: 'bars' });
  const lblEl = h('div', { class: 'bars-labels' });
  const info = h('pre', { class: 'code-mini' });
  const stats = h('div', { class: 'stat-row' });

  body.append(
    h('div', { class: 'controls' }, modelSeg, tempSl),
    h('div', { class: 'controls' }, stepBtn, runBtn, resetBtn),
    h('p', { class: 'panel-title' }, 'decode(idx[0].tolist())'),
    out,
    h('div', { class: 'panel' }, h('p', { class: 'panel-title' }, 'Son token için olasılıklar (en yüksek 12)'), barsEl, lblEl, info),
    stats
  );

  function probsFor(last) {
    const logits = (state.model === 'random' ? models.random : models.trained)[last];
    return softmax(logits.map((z) => z / state.temp));
  }

  function sample(p) {
    let r = rng();
    for (let i = 0; i < p.length; i++) {
      r -= p[i];
      if (r <= 0) return i;
    }
    return p.length - 1;
  }

  function step(n) {
    for (let k = 0; k < n; k++) {
      const p = probsFor(state.idx[state.idx.length - 1]);
      state.idx.push(sample(p));
    }
    state.fresh = n;
    if (state.idx.length > 1200) state.idx = state.idx.slice(-1200);
    render();
  }

  function render() {
    const text = state.idx.map((i) => VOCAB[i]);
    const cut = text.length - state.fresh;
    out.replaceChildren(text.slice(0, cut).join(''), h('span', { class: 'new' }, text.slice(cut).join('')));
    out.scrollTop = out.scrollHeight;

    const last = state.idx[state.idx.length - 1];
    const p = probsFor(last);
    const top = p
      .map((v, i) => [v, i])
      .sort((a, b) => b[0] - a[0])
      .slice(0, 12);
    const max = top[0][0];
    barsEl.replaceChildren(...top.map(([v]) => h('div', { class: 'b', style: { height: `${(v / max) * 100}%` } }, h('span', {}, v.toFixed(2)))));
    lblEl.replaceChildren(...top.map(([, i]) => h('span', {}, showChar(VOCAB[i]))));
    info.textContent =
      `idx.shape = (1, ${state.idx.length})   son token = ${last} ('${showChar(VOCAB[last])}')\n` +
      `logits = table[${last}]            -> (1, 65)\n` +
      `probs  = softmax(logits / ${state.temp.toFixed(1)})  -> (1, 65), toplam = 1\n` +
      `idx_next = torch.multinomial(probs, 1); idx = torch.cat((idx, idx_next), dim=1)`;

    const stat = (k, v, s) => h('div', { class: 'stat' }, h('div', { class: 'k' }, k), h('div', { class: 'v' }, v, h('small', {}, ` ${s}`)));
    stats.replaceChildren(
      stat('Uniform beklenti', '4.17', '−ln(1/65)'),
      stat('Rastgele logits kaybı', models.lossRandom.toFixed(2), 'N(0,1) tablo'),
      stat('Sayım bigram kaybı', models.lossTrained.toFixed(2), 'bu parça üzerinde')
    );
  }

  render();
}
