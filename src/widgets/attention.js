import { h, segmented, slider, widgetShell, mulberry32, randnFactory, randMatrix, matmul, transpose, softmax, variance, fmt, heat, textOn, diverge, onThemeChange } from './util.js';

const VOWELS = new Set('aeıioöuüAEIİOÖUÜ'.split(''));
const isVowel = (c) => VOWELS.has(c);
const isLetter = (c) => /\p{L}/u.test(c);

function hashSeed(str) {
  let x = 2166136261;
  for (const c of str) x = Math.imul(x ^ c.codePointAt(0), 16777619);
  return x >>> 0;
}

export function initAttentionLab(el) {
  const body = widgetShell(el, {
    tag: 'Modül 3',
    title: 'Causal Masking & Self-Attention Laboratuvarı',
    hint: "Versiyonlar arasında geçiş yapın. Token'lara tıklayarak o token'ın satırını (query) inceleyin. Versiyon 4'te Query · Key skorlarını, -inf causal mask'ı ve softmax ağırlıklarını; Ölçekleme sekmesinde 1/√head_size'ın etkisini canlı görün.",
  });

  const state = { tab: 'v4', word: 'sessizce', sel: 7, playing: null, v3stage: 2, v4stage: 'softmax', mask: true, scale: true, hs: 16, mode: 'intuition', seed: 1337, hsVar: 16, factor: 1 };

  const tabs = segmented(
    [
      ['v1', 'Versiyon 1 · for döngüsü'],
      ['v2', 'Versiyon 2 · wei @ x'],
      ['v3', 'Versiyon 3 · softmax'],
      ['v4', 'Versiyon 4 · self-attention'],
      ['scale', 'Ölçekleme'],
    ],
    state.tab,
    (v) => {
      state.tab = v;
      stopPlay();
      render();
    }
  );
  const wordInput = h('input', { type: 'text', maxlength: 8, value: state.word, 'aria-label': "Token'lar (en fazla 8 karakter)", style: { width: '150px', fontFamily: 'var(--font-mono)' } });
  wordInput.addEventListener('input', () => {
    const w = [...wordInput.value].slice(0, 8).join('');
    if (w.length < 2) return;
    state.word = w;
    state.sel = Math.min(state.sel, w.length - 1);
    render();
  });
  const tokRow = h('div', { class: 'tokens-row', role: 'group', 'aria-label': "Token'lar" });
  const view = h('div');
  body.append(
    h('div', { class: 'controls' }, tabs),
    h('div', { class: 'controls' }, h('label', { class: 'control' }, "Token'lar (T ≤ 8):", wordInput), h('span', { class: 'control muted', style: { fontSize: '13px' } }, "token'a tıklayın → satır seçilir")),
    tokRow,
    view
  );

  function stopPlay() {
    if (state.playing) clearInterval(state.playing);
    state.playing = null;
  }

  // ---------- veri ----------
  function toyX(C) {
    const toks = [...state.word];
    return toks.map((c, t) => {
      const r = randnFactory(mulberry32(hashSeed(c) ^ (C * 7919)));
      const p = randnFactory(mulberry32(1000 + t * 31 + C));
      return Array.from({ length: C }, () => r() + 0.5 * p());
    });
  }

  function attentionData() {
    const toks = [...state.word];
    const T = toks.length;
    const hs = state.mode === 'intuition' ? 2 : state.hs;
    let q;
    let k;
    let v;
    if (state.mode === 'intuition') {
      // kanal 0: "sessiz harf arıyorum / sessiz harfim", kanal 1: "sesli harf arıyorum / sesli harfim"
      const noise = randnFactory(mulberry32(7));
      q = toks.map((c) => (isVowel(c) ? [2.4, 0] : isLetter(c) ? [0, 1.6] : [0.3, 0.3]).map((x) => x + 0.15 * noise()));
      k = toks.map((c) => (isVowel(c) ? [0, 2.4] : isLetter(c) ? [2.4, 0] : [0, 0]).map((x) => x + 0.15 * noise()));
      v = toks.map((c, t) => [isVowel(c) ? 1 : 0, isLetter(c) && !isVowel(c) ? 1 : 0, t / (T - 1 || 1)]);
    } else {
      const C = 32;
      const x = toyX(C);
      const randn = randnFactory(mulberry32(state.seed));
      const s = 1 / Math.sqrt(C);
      const Wq = randMatrix(C, hs, randn, s);
      const Wk = randMatrix(C, hs, randn, s);
      const Wv = randMatrix(C, hs, randn, s);
      // x'i normalize et ki q, k bileşenleri ~N(0,1) olsun
      const xn = x.map((row) => {
        const m = row.reduce((a, b) => a + b, 0) / C;
        const sd = Math.sqrt(row.reduce((a, b) => a + (b - m) ** 2, 0) / C) || 1;
        return row.map((z) => (z - m) / sd);
      });
      q = matmul(xn, Wq);
      k = matmul(xn, Wk);
      v = matmul(xn, Wv);
    }
    const raw = matmul(q, transpose(k));
    const scaleF = state.scale ? 1 / Math.sqrt(hs) : 1;
    const scaled = raw.map((r) => r.map((z) => z * scaleF));
    const masked = scaled.map((r, t) => r.map((z, i) => (state.mask && i > t ? -Infinity : z)));
    const wei = masked.map(softmax);
    const out = matmul(wei, v);
    return { toks, T, hs, q, k, v, raw, scaled, masked, wei, out, scaleF };
  }

  // ---------- çizim yardımcıları ----------
  function tokenButtons() {
    const toks = [...state.word];
    tokRow.replaceChildren(
      ...toks.map((c, t) => {
        const cls = state.tab === 'v4' && state.mode === 'intuition' ? (isVowel(c) ? ' vowel' : isLetter(c) ? ' cons' : '') : '';
        const b = h('button', { type: 'button', class: `tok-btn${cls}`, 'aria-pressed': String(t === state.sel), title: `t = ${t}` }, c === ' ' ? '␣' : c, h('small', {}, `t=${t}`));
        b.addEventListener('click', () => {
          stopPlay();
          state.sel = t;
          render();
        });
        return b;
      })
    );
  }

  function heatmap(M, { labels, kind = 'prob', sel = null, rowLabels, colLabels, decimals = 2, onCell } = {}) {
    const rows = M.length;
    const cols = M[0].length;
    const g = h('div', { class: 'matrix', style: { gridTemplateColumns: `auto repeat(${cols}, auto)` } });
    g.appendChild(h('div', { class: 'm lbl' }, ''));
    for (let j = 0; j < cols; j++) g.appendChild(h('div', { class: 'm lbl' }, colLabels ? colLabels[j] : labels[j]));
    const finite = M.flat().filter((x) => Number.isFinite(x));
    const maxAbs = Math.max(1e-6, ...finite.map(Math.abs));
    for (let i = 0; i < rows; i++) {
      g.appendChild(h('div', { class: 'm lbl' }, rowLabels ? rowLabels[i] : labels[i]));
      for (let j = 0; j < cols; j++) {
        const z = M[i][j];
        let bg;
        let color = 'var(--fg)';
        if (z === -Infinity) bg = 'var(--bg-sunken)';
        else if (kind === 'prob') {
          bg = heat(z);
          color = textOn(z);
        } else bg = diverge(z, maxAbs);
        const cell = h('div', { class: `m${z === -Infinity ? ' neg-inf' : ''}${sel === i ? ' rowsel' : ''}`, style: { background: bg, color, cursor: onCell ? 'pointer' : 'default' }, title: `[${i}, ${j}] = ${fmt(z, 4)}` }, fmt(z, decimals));
        if (onCell) cell.addEventListener('click', () => onCell(i, j));
        g.appendChild(cell);
      }
    }
    return h('div', { class: 'matrix-wrap' }, g);
  }

  const panel = (title, ...kids) => h('div', { class: 'panel' }, h('p', { class: 'panel-title' }, title), ...kids);
  const code = (txt) => h('pre', { class: 'code-mini' }, txt);

  // ---------- Versiyon 1 ----------
  function renderV1() {
    const x = toyX(2);
    const T = x.length;
    const labels = [...state.word].map((c) => (c === ' ' ? '␣' : c));
    const xbow = x.map((_, t) => [0, 1].map((c) => x.slice(0, t + 1).reduce((s, r) => s + r[c], 0) / (t + 1)));
    const t = state.sel;
    const play = h(
      'button',
      {
        type: 'button',
        class: 'btn primary',
        onclick: () => {
          stopPlay();
          state.sel = 0;
          render();
          state.playing = setInterval(() => {
            if (state.sel >= T - 1) return stopPlay();
            state.sel += 1;
            render();
          }, 700);
        },
      },
      '▶ Döngüyü oynat'
    );
    const tbl = (M, title, hlRows) =>
      h(
        'div',
        {},
        h('div', { class: 'mono muted', style: { fontSize: '12px', marginBottom: '4px' } }, title),
        h(
          'div',
          { class: 'matrix', style: { gridTemplateColumns: 'auto auto auto' } },
          h('div', { class: 'm lbl' }, ''),
          h('div', { class: 'm lbl' }, 'c0'),
          h('div', { class: 'm lbl' }, 'c1'),
          ...M.flatMap((r, i) => [
            h('div', { class: 'm lbl' }, `${i}:${labels[i]}`),
            ...r.map((v) => h('div', { class: `m${hlRows(i) ? ' sel' : ''}`, style: { background: hlRows(i) ? 'color-mix(in srgb, var(--c-attn) 16%, var(--bg-elev))' : 'var(--bg-soft)' } }, fmt(v, 3))),
          ])
        )
      );
    view.replaceChildren(
      h('div', { class: 'controls' }, play),
      h('div', { class: 'matrix-row' }, tbl(x, 'x[b=0] · (T, C=2)', (i) => i <= t), h('span', { class: 'op' }, '→'), tbl(xbow, 'xbow[b=0] · (T, C=2)', (i) => i === t)),
      code(
        `for t in range(T):\n    xprev = x[b, :t+1]              # t=${t}: satır 0..${t} -> (${t + 1}, 2)\n    xbow[b, t] = torch.mean(xprev, 0)\n\n` +
          `xbow[0, ${t}] = ( ${x
            .slice(0, t + 1)
            .map((r) => `[${fmt(r[0], 2)}, ${fmt(r[1], 2)}]`)
            .join(' + ')} ) / ${t + 1}\n            = [${fmt(xbow[t][0], 3)}, ${fmt(xbow[t][1], 3)}]`
      ),
      h('p', { class: 'muted', style: { fontSize: '13.5px', marginTop: '8px' } }, 'Her konum, kendisi dahil geçmişteki tüm vektörlerin eşit ağırlıklı ortalamasını alır (bag-of-words). Doğru ama iç içe Python döngüleri yavaştır.')
    );
  }

  // ---------- Versiyon 2 ----------
  function renderV2() {
    const x = toyX(2);
    const T = x.length;
    const labels = [...state.word].map((c) => (c === ' ' ? '␣' : c));
    const wei = Array.from({ length: T }, (_, i) => Array.from({ length: T }, (_, j) => (j <= i ? 1 / (i + 1) : 0)));
    const out = matmul(wei, x);
    const t = state.sel;
    view.replaceChildren(
      h(
        'div',
        { class: 'matrix-row' },
        h('div', {}, h('div', { class: 'mono muted', style: { fontSize: '12px' } }, 'wei = tril / sum · (T, T)'), heatmap(wei, { labels, sel: t, onCell: (i) => ((state.sel = i), render()) })),
        h('span', { class: 'op' }, '@'),
        h('div', {}, h('div', { class: 'mono muted', style: { fontSize: '12px' } }, 'x · (T, 2)'), heatmap(x, { rowLabels: labels, colLabels: ['c0', 'c1'], kind: 'signed' })),
        h('span', { class: 'op' }, '='),
        h('div', {}, h('div', { class: 'mono muted', style: { fontSize: '12px' } }, 'xbow2 · (T, 2)'), heatmap(out, { rowLabels: labels, colLabels: ['c0', 'c1'], kind: 'signed', sel: t }))
      ),
      code(
        `wei = torch.tril(torch.ones(T, T))\nwei = wei / wei.sum(1, keepdim=True)\nxbow2 = wei @ x          # (T, T) @ (B, T, C) -> (B, T, C)  batched matmul\n` +
          `torch.allclose(xbow, xbow2)  # True\n\nsatır ${t}: wei[${t}] = [${wei[t].map((v) => fmt(v, 2)).join(', ')}]`
      )
    );
  }

  // ---------- Versiyon 3 ----------
  function renderV3() {
    const toks = [...state.word];
    const T = toks.length;
    const labels = toks.map((c) => (c === ' ' ? '␣' : c));
    const zeros = Array.from({ length: T }, () => new Array(T).fill(0));
    const masked = zeros.map((r, i) => r.map((z, j) => (j > i ? -Infinity : z)));
    const sm = masked.map(softmax);
    const stages = [
      ['wei = torch.zeros((T, T))', zeros, 'signed'],
      ["wei.masked_fill(tril == 0, float('-inf'))", masked, 'signed'],
      ['F.softmax(wei, dim=-1)', sm, 'prob'],
    ];
    const seg = segmented(
      stages.map((s, i) => [i, ['1 · zeros', '2 · masked_fill', '3 · softmax'][i]]),
      state.v3stage,
      (v) => ((state.v3stage = v), render())
    );
    const [title, M, kind] = stages[state.v3stage];
    const t = state.sel;
    const row = masked[t];
    view.replaceChildren(
      h('div', { class: 'controls' }, seg),
      h('div', { class: 'mono muted', style: { fontSize: '12px' } }, title),
      heatmap(M, { labels, kind, sel: t, onCell: (i) => ((state.sel = i), render()) }),
      code(
        `satır ${t}:  [${row.map((z) => fmt(z, 0)).join(', ')}]\n` +
          `exp     →  [${row.map((z) => (z === -Infinity ? '0' : '1')).join(', ')}]   (e^0 = 1, e^-inf = 0)\n` +
          `softmax →  [${sm[t].map((z) => fmt(z, 3)).join(', ')}]`
      ),
      h('p', { class: 'muted', style: { fontSize: '13.5px', marginTop: '8px' } }, "Sonuç Versiyon 2'deki ortalama matrisiyle birebir aynı. Fark şu: sıfırlar artık değiştirilebilir 'affinity' değerleri. Versiyon 4'te bunlar veriye bağlı hâle gelecek.")
    );
  }

  // ---------- Versiyon 4 ----------
  const v4 = (() => {
    const modeSeg = segmented(
      [
        ['intuition', 'Sesli → sessiz sezgisi'],
        ['random', 'Rastgele W_q, W_k, W_v'],
      ],
      state.mode,
      (v) => ((state.mode = v), render())
    );
    const stageSeg = segmented(
      [
        ['raw', '1 · skorlar (q·kᵀ)'],
        ['masked', '2 · causal mask'],
        ['softmax', '3 · softmax'],
      ],
      state.v4stage,
      (v) => ((state.v4stage = v), render())
    );
    const maskSw = h('label', { class: 'switch' }, h('input', { type: 'checkbox', checked: state.mask }), 'causal mask (decoder)');
    maskSw.querySelector('input').addEventListener('change', (e) => ((state.mask = e.target.checked), render()));
    const scaleSw = h('label', { class: 'switch' }, h('input', { type: 'checkbox', checked: state.scale }), '× 1/√head_size');
    scaleSw.querySelector('input').addEventListener('change', (e) => ((state.scale = e.target.checked), render()));
    const hsSl = slider({ label: 'head_size', min: 2, max: 128, step: 2, value: state.hs, onInput: (v) => ((state.hs = v), render()) });
    const reseed = h('button', { type: 'button', class: 'btn', onclick: () => ((state.seed = Math.floor(Math.random() * 1e6)), render()) }, '🎲 ağırlıklar');
    const note = h('p', { class: 'muted', style: { fontSize: '13.5px' } });
    const results = h('div');
    const root = h('div', {}, h('div', { class: 'controls' }, modeSeg, reseed), h('div', { class: 'controls' }, maskSw, scaleSw, hsSl), note, h('div', { class: 'controls' }, stageSeg), results);
    return { root, results, note, hsSl, reseed };
  })();

  function renderV4() {
    const d = attentionData();
    const labels = d.toks.map((c) => (c === ' ' ? '␣' : c));
    const t = state.sel;
    const intuition = state.mode === 'intuition';
    v4.hsSl.style.display = intuition ? 'none' : '';
    v4.reseed.style.display = intuition ? 'none' : '';
    v4.note.textContent = intuition
      ? "Sezgi modu (head_size = 2): sesli harflerin query'si 'sessiz harf arıyorum' kanalında, sessiz harflerin key'i 'ben sessiz harfim' kanalında yüksektir. Bir sesli harf seçin: ağırlık geçmişteki sessiz harflere toplanır."
      : `x: (T=${d.T}, C=32) rastgele embedding (token + konum). q = x·W_q, k = x·W_k, v = x·W_v → (T, ${d.hs}). head_size'ı büyütüp ölçeklemeyi kapatın: softmax sivrileşir.`;

    const M = state.v4stage === 'raw' ? d.scaled : state.v4stage === 'masked' ? d.masked : d.wei;
    const kind = state.v4stage === 'softmax' ? 'prob' : 'signed';

    const rows = d.toks.map((c, i) => {
      const isMasked = d.masked[t][i] === -Infinity;
      const w = d.wei[t][i];
      return h(
        'div',
        { class: `row${isMasked ? ' masked' : ''}` },
        h('span', {}, `k${i} '${labels[i]}'`),
        h('span', { class: 'meter' }, h('i', { style: { width: `${w * 100}%` } })),
        h('span', { title: 'q·k (ölçekli)' }, isMasked ? '-inf' : fmt(d.scaled[t][i], 2)),
        h('span', { style: { textAlign: 'right' } }, fmt(w, 3))
      );
    });
    const maxW = Math.max(...d.wei[t]);
    const ent = -d.wei[t].reduce((s, p) => s + (p > 0 ? p * Math.log(p) : 0), 0);
    const nVisible = state.mask ? t + 1 : d.T;
    const outVec = d.out[t].slice(0, 6);
    const stageTitle = { raw: state.scale ? 'q·kᵀ / √head_size' : 'q·kᵀ (ölçeksiz)', masked: "masked_fill(tril == 0, -inf)", softmax: 'softmax(dim=-1)' }[state.v4stage];

    v4.results.replaceChildren(
      h(
        'div',
        { class: 'grid-2' },
        h('div', {}, h('div', { class: 'mono muted', style: { fontSize: '12px' } }, `wei · (T, T) · ${stageTitle}`), heatmap(M, { labels, kind, sel: t, onCell: (i) => ((state.sel = i), render()) })),
        panel(
          `query t=${t} '${labels[t]}' → key'ler`,
          h('div', { class: 'dot-list' }, h('div', { class: 'row muted' }, h('span', {}, 'key'), h('span', {}, 'ağırlık'), h('span', {}, 'skor'), h('span', { style: { textAlign: 'right' } }, 'softmax')), ...rows),
          h(
            'div',
            { class: 'stat-row' },
            h('div', { class: 'stat' }, h('div', { class: 'k' }, 'max ağırlık'), h('div', { class: 'v' }, fmt(maxW, 2))),
            h('div', { class: 'stat' }, h('div', { class: 'k' }, 'entropy'), h('div', { class: 'v' }, fmt(ent, 2), h('small', {}, ` / ln ${nVisible} = ${fmt(Math.log(nVisible), 2)}`)))
          )
        )
      ),
      code(
        `q[${t}] = [${d.q[t].slice(0, 4).map((z) => fmt(z, 2)).join(', ')}${d.hs > 4 ? ', …' : ''}]   (head_size = ${d.hs})\n` +
          `wei[${t}] = softmax( q[${t}] · kᵀ${state.scale ? ` * ${fmt(d.scaleF, 3)}` : ''}${state.mask ? ' + mask' : ''} )\n` +
          `out[${t}] = Σ_i wei[${t}, i] · v[i] = [${outVec.map((z) => fmt(z, 2)).join(', ')}${d.out[t].length > 6 ? ', …' : ''}]` +
          (state.mask ? '' : "\n# mask kapalı: encoder block, gelecekteki token'lar da görülüyor")
      )
    );
    if (view.firstChild !== v4.root) view.replaceChildren(v4.root);
  }

  // ---------- Ölçekleme ----------
  const sc = (() => {
    const hsSl = slider({ label: 'head_size (d_k)', min: 1, max: 256, value: state.hsVar, onInput: (v) => ((state.hsVar = v), render()) });
    const fSl = slider({ label: 'çarpan', min: 1, max: 16, step: 0.5, value: state.factor, format: (v) => `×${v}`, onInput: (v) => ((state.factor = v), render()) });
    const top = h('div');
    const sharp = h('div');
    const root = h(
      'div',
      {},
      h('div', { class: 'controls' }, hsSl),
      top,
      panel(
        'Softmax keskinleşmesi: softmax([0.1, -0.2, 0.3, -0.2, 0.5] × çarpan)',
        h('div', { class: 'controls' }, fSl),
        sharp,
        h('p', { class: 'muted', style: { fontSize: '13px', margin: '8px 0 0' } }, "Çarpan büyüdükçe dağılım en büyük değere (0.5) doğru one-hot'a yaklaşır. ×8'de en büyük ağırlık ≈ 0.80 olur.")
      )
    );
    return { root, top, sharp };
  })();

  function barChart(p, labels, color) {
    return h(
      'div',
      {},
      h('div', { class: 'bars', style: { height: '110px' } }, ...p.map((v) => h('div', { class: 'b', style: { height: `${Math.max(1, v * 100)}%`, background: color } }, h('span', {}, v.toFixed(2))))),
      h('div', { class: 'bars-labels' }, ...labels.map((l) => h('span', {}, l)))
    );
  }

  function renderScale() {
    const N = 1500;
    const d = state.hsVar;
    const randn = randnFactory(mulberry32(99 + d));
    const dots = [];
    for (let n = 0; n < N; n++) {
      let s = 0;
      for (let i = 0; i < d; i++) s += randn() * randn();
      dots.push(s);
    }
    const vRaw = variance(dots);
    const vScaled = variance(dots.map((z) => z / Math.sqrt(d)));

    const rr = randnFactory(mulberry32(5 + d));
    const q = Array.from({ length: d }, rr);
    const ks = Array.from({ length: 8 }, () => Array.from({ length: d }, rr));
    const raw = ks.map((k) => k.reduce((s, kv, i) => s + kv * q[i], 0));
    const pRaw = softmax(raw);
    const pScaled = softmax(raw.map((z) => z / Math.sqrt(d)));
    const kl = ks.map((_, i) => `k${i}`);

    sc.top.replaceChildren(
      h(
        'div',
        { class: 'stat-row' },
        h('div', { class: 'stat' }, h('div', { class: 'k' }, 'Var(q·k) — ölçeksiz'), h('div', { class: 'v' }, fmt(vRaw, 2), h('small', {}, ` ≈ d_k = ${d}`))),
        h('div', { class: 'stat' }, h('div', { class: 'k' }, 'Var(q·k / √d_k)'), h('div', { class: 'v' }, fmt(vScaled, 2), h('small', {}, ' ≈ 1'))),
        h('div', { class: 'stat' }, h('div', { class: 'k' }, 'max ağırlık (ölçeksiz / ölçekli)'), h('div', { class: 'v' }, `${fmt(Math.max(...pRaw), 2)} / ${fmt(Math.max(...pScaled), 2)}`))
      ),
      h('p', { class: 'muted', style: { fontSize: '13px', margin: '6px 0 0' } }, `${N} adet rastgele q, k ~ N(0, I) çifti üzerinden ölçülen varyans. Aşağıda aynı q ve 8 key için tek bir attention satırı.`),
      h(
        'div',
        { class: 'grid-2', style: { marginTop: '10px' } },
        panel("Ölçeksiz: softmax(q·kᵀ) — one-hot'a çöker", barChart(pRaw, kl, 'var(--c-attn)')),
        panel('Ölçekli: softmax(q·kᵀ / √d_k) — dağınık', barChart(pScaled, kl, 'var(--c-ffn)'))
      )
    );
    const base = [0.1, -0.2, 0.3, -0.2, 0.5];
    sc.sharp.replaceChildren(barChart(softmax(base.map((z) => z * state.factor)), base.map(String), 'var(--accent)'));
    if (view.firstChild !== sc.root) view.replaceChildren(sc.root);
  }

  function render() {
    tokRow.style.display = state.tab === 'scale' ? 'none' : '';
    wordInput.closest('.controls').style.display = state.tab === 'scale' ? 'none' : '';
    tokenButtons();
    if (state.tab === 'v1') renderV1();
    else if (state.tab === 'v2') renderV2();
    else if (state.tab === 'v3') renderV3();
    else if (state.tab === 'v4') renderV4();
    else renderScale();
  }

  onThemeChange(render);
  render();
}
