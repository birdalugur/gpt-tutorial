import { SHAKESPEARE, STOI, h, showChar, mulberry32, slider, widgetShell, segmented } from './util.js';

const TEXTS = {
  shakespeare: SHAKESPEARE,
  kisa: 'First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n',
};

export function initBatchViz(el) {
  const body = widgetShell(el, {
    tag: 'Modül 2',
    title: 'block_size & (B, T) Batch Görselleştirici',
    hint: "block_size ve batch_size'ı değiştirin. Üstte tek bir block_size + 1 penceresinden çıkan tüm (context → target) çiftlerini, altta get_batch'in ürettiği (B, T) tensor'larını görün. Bir çiftin üzerine gelince ilgili hücreler vurgulanır.",
  });

  const state = { block: 8, batch: 4, seed: 1337, source: 'shakespeare', custom: '', row: 0, active: null };

  const textInput = h('input', { type: 'text', placeholder: 'Kendi metniniz (yalnızca İngilizce karakterler)', style: { flex: '1 1 260px' }, 'aria-label': 'Özel metin' });
  textInput.addEventListener('input', () => {
    state.custom = textInput.value;
    state.source = 'custom';
    srcSeg.set('custom');
    render();
  });
  const srcSeg = segmented(
    [
      ['shakespeare', 'Shakespeare'],
      ['kisa', 'Kısa örnek'],
      ['custom', 'Kendi metnim'],
    ],
    state.source,
    (v) => {
      state.source = v;
      render();
    }
  );

  const blockSl = slider({ label: 'block_size', min: 1, max: 16, value: state.block, onInput: (v) => ((state.block = v), render()) });
  const batchSl = slider({ label: 'batch_size', min: 1, max: 8, value: state.batch, onInput: (v) => ((state.batch = v), (state.row = Math.min(state.row, v - 1)), render()) });
  const reseed = h('button', { type: 'button', class: 'btn', onclick: () => ((state.seed = Math.floor(Math.random() * 1e6)), render()) }, '🎲 Yeni rastgele offset');
  const seedLbl = h('span', { class: 'control mono' });

  const windowEl = h('div');
  const pairsEl = h('div', { class: 'pairs' });
  const gridEl = h('div');
  const codeEl = h('pre', { class: 'code-mini' });

  body.append(
    h('div', { class: 'controls' }, srcSeg, textInput),
    h('div', { class: 'controls' }, blockSl, batchSl, reseed, seedLbl),
    h('div', { class: 'panel' }, h('p', { class: 'panel-title' }, 'Tek bir chunk: block_size + 1 karakter'), windowEl, pairsEl),
    h('div', { class: 'panel' }, h('p', { class: 'panel-title' }, "get_batch('train') çıktısı"), gridEl, codeEl)
  );

  function getData() {
    let txt = state.source === 'custom' ? state.custom : TEXTS[state.source];
    txt = [...(txt || '')].filter((c) => STOI[c] !== undefined).join('');
    return txt;
  }

  function cell(c, cls = '', withId = true) {
    return h('span', { class: `cell ${cls}` }, showChar(c), withId ? h('span', { class: 'id' }, String(STOI[c])) : null);
  }

  function render() {
    const text = getData();
    const T = state.block;
    const B = state.batch;
    seedLbl.textContent = `seed: ${state.seed}`;
    if (text.length < T + 2) {
      windowEl.replaceChildren(h('p', { class: 'bad-text' }, `Metin en az ${T + 2} geçerli karakter içermeli (şu an ${text.length}).`));
      pairsEl.replaceChildren();
      gridEl.replaceChildren();
      codeEl.textContent = '';
      return;
    }
    const rng = mulberry32(state.seed);
    const ix = Array.from({ length: B }, () => Math.floor(rng() * (text.length - T)));
    const xs = ix.map((i) => [...text.slice(i, i + T)]);
    const ys = ix.map((i) => [...text.slice(i + 1, i + T + 1)]);

    // tek pencere
    const i0 = ix[state.row];
    const chunk = [...text.slice(i0, i0 + T + 1)];
    const act = state.active;
    const xRow = h('div', { class: 'seq' }, h('span', { class: 'seq-label' }, 'x'));
    const yRow = h('div', { class: 'seq', style: { marginTop: '4px' } }, h('span', { class: 'seq-label' }, 'y'));
    const chunkRow = h('div', { class: 'seq', style: { marginBottom: '8px' } }, h('span', { class: 'seq-label' }, 'chunk'));
    chunk.forEach((c, j) => {
      const inX = j < T;
      const inY = j > 0;
      chunkRow.appendChild(cell(c, inX && inY ? 'both' : inX ? 'x' : 'y'));
    });
    for (let t = 0; t < T; t++) {
      let cls = 'x';
      if (act !== null) cls += t <= act ? ' ctx' : ' dim';
      xRow.appendChild(cell(chunk[t], cls));
    }
    for (let t = 0; t < T; t++) {
      let cls = 'y';
      if (act !== null) cls += t === act ? ' target' : ' dim';
      yRow.appendChild(cell(chunk[t + 1], cls));
    }
    windowEl.replaceChildren(
      h('div', { class: 'muted', style: { fontSize: '13px', marginBottom: '6px' } }, `batch satırı ${state.row} · offset i = ${i0} · train_data[i : i+${T + 1}]`),
      chunkRow,
      xRow,
      yRow,
      h('div', { class: 'legend' }, h('span', {}, h('i', { style: { background: 'var(--c-tok)' } }), 'x = data[i : i+block_size]'), h('span', {}, h('i', { style: { background: 'var(--c-ffn)' } }), 'y = data[i+1 : i+block_size+1]'))
    );

    pairsEl.replaceChildren(
      ...Array.from({ length: T }, (_, t) => {
        const ctx = chunk.slice(0, t + 1);
        const el = h(
          'div',
          { class: `pair${act === t ? ' active' : ''}`, tabindex: 0 },
          h('span', { class: 'mono muted' }, `t=${t}`),
          h('span', {}, 'bağlam'),
          h('span', { class: 'ctx-str' }, `"${ctx.map(showChar).join('')}"`),
          h('span', { class: 'mono muted' }, `[${ctx.map((c) => STOI[c]).join(', ')}]`),
          h('span', {}, '→ hedef'),
          h('span', { class: 'tgt-str' }, `"${showChar(chunk[t + 1])}"`),
          h('span', { class: 'mono muted' }, `(${STOI[chunk[t + 1]]})`)
        );
        const activate = () => {
          if (state.active === t) return;
          state.active = t;
          render();
        };
        el.addEventListener('mouseenter', activate);
        el.addEventListener('click', activate);
        return el;
      })
    );
    pairsEl.onmouseleave = () => {
      if (state.active === null) return;
      state.active = null;
      render();
    };

    // batch ızgarası
    const mk = (rows, label, cls) =>
      h(
        'div',
        { style: { marginBottom: '10px' } },
        h('div', { class: 'mono', style: { fontSize: '13px', marginBottom: '4px' } }, `${label}.shape = (${B}, ${T})`),
        h(
          'div',
          { class: 'batch-grid' },
          ...rows.map((r, b) =>
            h(
              'div',
              { class: 'batch-row', style: { cursor: 'pointer', opacity: b === state.row ? '1' : '0.8' }, onclick: () => ((state.row = b), render()), title: 'Bu satırı yukarıda incele' },
              h('span', { class: 'seq-label' }, `b=${b}${b === state.row ? ' ◀' : ''}`),
              ...r.map((c) => cell(c, cls))
            )
          )
        )
      );
    gridEl.replaceChildren(
      mk(xs, 'xb', 'x'),
      mk(ys, 'yb', 'y'),
      h('div', { class: 'stat-row' }, ...[
        ['B (batch_size)', B],
        ['T (block_size)', T],
        ['Bağımsız örnek (B·T)', B * T],
        ['Rastgele offset ix', `[${ix.join(', ')}]`],
      ].map(([k, v]) => h('div', { class: 'stat' }, h('div', { class: 'k' }, k), h('div', { class: 'v', style: { fontSize: String(v).length > 12 ? '13px' : '20px' } }, String(v)))))
    );
    codeEl.textContent = `ix = torch.randint(len(data) - ${T}, (${B},))   # ${B} rastgele başlangıç\nx  = torch.stack([data[i:i+${T}] for i in ix])       # (${B}, ${T})\ny  = torch.stack([data[i+1:i+${T + 1}] for i in ix])   # (${B}, ${T})`;
  }

  render();
}
