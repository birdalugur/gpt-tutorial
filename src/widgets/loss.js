import { h, segmented, widgetShell } from './util.js';

const STAGES = [
  { short: 'Bigram (eğitimsiz)', lines: ['Bigram', 'eğitimsiz'], loss: 4.87, what: 'Rastgele başlatılmış nn.Embedding(65, 65). Tek batch üzerinde ölçülen başlangıç kaybı.', detail: 'Uniform tahmin için beklenen değer −ln(1/65) ≈ 4.17. Başlangıçtaki rastgele logits biraz "yanlış güvenli" olduğu için kayıp daha yüksek.', code: 'self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)' },
  { short: 'Bigram (eğitilmiş)', lines: ['Bigram', 'eğitilmiş'], loss: 2.5, what: 'AdamW ile eğitilmiş bigram: yalnızca son karaktere bakar.', detail: 'bigram.py: batch_size=32, block_size=8, lr=1e-2, 3000 iterasyon. Token\'lar birbirleriyle konuşmuyor.', code: 'optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)' },
  { short: '+ Self-attention head', lines: ['+ tek', 'head'], loss: 2.4, what: 'Token + position embedding, n_embd=32 ve tek bir self-attention head.', detail: 'lr 1e-2 → 1e-3 (self-attention yüksek lr\'a dayanıksız), 5000 iterasyon; generate içinde idx[:, -block_size:] kırpması.', code: 'self.sa_head = Head(n_embd)\nx = self.sa_head(tok_emb + pos_emb)' },
  { short: '+ Multi-head (4×8)', lines: ['+ multi-', 'head'], loss: 2.28, what: '4 paralel iletişim kanalı, her biri 8 boyutlu; çıktılar concat edilir.', detail: 'Grouped convolution benzeri: tek büyük head yerine birden çok küçük head farklı türde bilgi toplar.', code: 'self.sa_heads = MultiHeadAttention(4, n_embd//4)' },
  { short: '+ FeedForward', lines: ['+ Feed-', 'Forward'], loss: 2.24, what: 'Attention sonrası token başına Linear + ReLU.', detail: 'İletişimden sonra hesaplama: token\'lar topladıkları bilgi üzerinde "düşünür".', code: 'x = self.sa_heads(x)\nx = self.ffwd(x)' },
  { short: '+ Residual & blocks', lines: ['+ residual', 'blocks'], loss: 2.08, what: '3 Transformer block, residual connection, projection ve 4x genişletilmiş FFN.', detail: 'Gradient superhighway derin ağı eğitilebilir kılar. Train loss val loss\'un önüne geçmeye başlar: hafif overfitting.', code: 'x = x + self.sa(x)\nx = x + self.ffwd(x)' },
  { short: '+ LayerNorm', lines: ['+ Layer-', 'Norm'], loss: 2.06, what: 'Pre-norm LayerNorm (ln1, ln2) ve son ln_f.', detail: 'Sığ ağda küçük iyileşme; derin ağlarda etkisi çok daha belirgin.', code: 'x = x + self.sa(self.ln1(x))\nx = x + self.ffwd(self.ln2(x))' },
  { short: 'Ölçeklenmiş GPT', lines: ['Ölçekli', 'GPT'], loss: 1.48, what: 'n_layer=6, n_head=6, n_embd=384, block_size=256, batch_size=64, dropout=0.2, lr=3e-4.', detail: '~10.8M parameter, A100 üzerinde ~15 dakika. Dropout, büyüyen modelde overfitting\'i dengeler.', code: 'batch_size = 64; block_size = 256; n_embd = 384\nn_head = 6; n_layer = 6; dropout = 0.2' },
];

export function initLossChart(el) {
  const body = widgetShell(el, {
    tag: 'Modül 5',
    title: 'Validation Loss İlerleme Grafiği',
    hint: 'Her nokta bir mimari adımı temsil eder. Bir noktaya veya çubuğa tıklayarak o adımda neyin değiştiğini, kayıptaki düşüşü ve ilgili kodu görün.',
  });
  const state = { sel: STAGES.length - 1, kind: 'line' };
  const seg = segmented(
    [
      ['line', 'Çizgi'],
      ['bar', 'Çubuk'],
    ],
    state.kind,
    (v) => ((state.kind = v), render())
  );
  const prev = h('button', { type: 'button', class: 'btn', onclick: () => ((state.sel = Math.max(0, state.sel - 1)), render()) }, '← önceki');
  const next = h('button', { type: 'button', class: 'btn', onclick: () => ((state.sel = Math.min(STAGES.length - 1, state.sel + 1)), render()) }, 'sonraki →');
  const chart = h('div', { class: 'chart' });
  const info = h('div', { class: 'panel' });
  body.append(h('div', { class: 'controls' }, seg, prev, next), chart, info);
  let lastNarrow = null;
  new ResizeObserver(() => {
    const n = chart.clientWidth < 560;
    if (n !== lastNarrow) {
      lastNarrow = n;
      render();
    }
  }).observe(chart);

  const NS = 'http://www.w3.org/2000/svg';
  const s = (tag, attrs = {}, text) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    return e;
  };

  function render() {
    const narrow = chart.clientWidth > 0 && chart.clientWidth < 560;
    const W = narrow ? 440 : 760;
    const H = narrow ? 300 : 330;
    const m = { l: 40, r: 12, t: 22, b: narrow ? 44 : 64 };
    const yMin = 1.0;
    const yMax = 5.2;
    const x = (i) => m.l + ((W - m.l - m.r) * (i + 0.5)) / STAGES.length;
    const y = (v) => m.t + ((H - m.t - m.b) * (yMax - v)) / (yMax - yMin);
    const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Aşamalara göre validation loss grafiği' });
    for (let v = 1; v <= 5; v += 0.5) {
      svg.appendChild(s('line', { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), class: 'grid-line' }));
      if (Number.isInteger(v)) svg.appendChild(s('text', { x: m.l - 8, y: y(v) + 4, 'text-anchor': 'end', class: 'axis-t' }, v.toFixed(1)));
    }
    svg.appendChild(s('line', { x1: m.l, x2: W - m.r, y1: y(4.17), y2: y(4.17), stroke: 'var(--c-norm)', 'stroke-dasharray': '5 4', 'stroke-width': 1.5 }));
    svg.appendChild(s('text', { x: W - m.r - 4, y: y(4.17) - 6, 'text-anchor': 'end', class: 'axis-t', style: 'fill: var(--c-norm)' }, 'uniform: −ln(1/65) ≈ 4.17'));
    svg.appendChild(s('text', { x: 14, y: m.t + (H - m.t - m.b) / 2, class: 'axis-t', transform: `rotate(-90 14 ${m.t + (H - m.t - m.b) / 2})`, 'text-anchor': 'middle' }, 'val loss'));

    if (state.kind === 'line') {
      const d = STAGES.map((st, i) => `${i ? 'L' : 'M'}${x(i)},${y(st.loss)}`).join(' ');
      const area = `${d} L${x(STAGES.length - 1)},${y(yMin)} L${x(0)},${y(yMin)} Z`;
      svg.appendChild(s('path', { d: area, fill: 'var(--accent)', 'fill-opacity': 0.08 }));
      svg.appendChild(s('path', { d, fill: 'none', stroke: 'var(--accent)', 'stroke-width': 2.5 }));
    }
    const bw = ((W - m.l - m.r) / STAGES.length) * 0.56;
    STAGES.forEach((st, i) => {
      const active = i === state.sel;
      const g = s('g', { tabindex: 0, role: 'button', 'aria-label': `${st.short}: ${st.loss}`, style: 'cursor:pointer' });
      if (state.kind === 'bar') {
        g.appendChild(s('rect', { x: x(i) - bw / 2, y: y(st.loss), width: bw, height: y(yMin) - y(st.loss), rx: 6, fill: active ? 'var(--c-attn)' : 'var(--accent)', 'fill-opacity': active ? 1 : 0.7 }));
      } else {
        g.appendChild(s('circle', { cx: x(i), cy: y(st.loss), r: active ? 8 : 6, class: 'pt', fill: active ? 'var(--c-attn)' : 'var(--bg-elev)', stroke: active ? 'var(--c-attn)' : 'var(--accent)', 'stroke-width': 2.5 }));
      }
      g.appendChild(s('rect', { x: x(i) - (W - m.l - m.r) / STAGES.length / 2, y: m.t, width: (W - m.l - m.r) / STAGES.length, height: H - m.t - m.b + 60, fill: 'transparent' }));
      g.appendChild(s('text', { x: x(i), y: y(st.loss) - 14, 'text-anchor': 'middle', class: 'pt-label' }, st.loss.toFixed(2)));
      (narrow ? [String(i + 1)] : st.lines).forEach((line, k) => {
        g.appendChild(s('text', { x: x(i), y: H - m.b + 20 + k * 14, 'text-anchor': 'middle', class: 'axis-t', style: active ? 'fill: var(--fg); font-weight: 700' : '' }, line));
      });
      const pick = () => ((state.sel = i), render());
      g.addEventListener('click', pick);
      g.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          pick();
        }
      });
      svg.appendChild(g);
    });
    chart.replaceChildren(svg);

    const st = STAGES[state.sel];
    const before = state.sel > 0 ? STAGES[state.sel - 1].loss : null;
    info.replaceChildren(
      h('p', { class: 'panel-title' }, `Aşama ${state.sel + 1} / ${STAGES.length}`),
      h('h5', { style: { margin: '0 0 6px', fontSize: '17px' } }, st.short),
      h('p', { style: { margin: '0 0 6px' } }, st.what),
      h('p', { class: 'muted', style: { margin: '0 0 8px', fontSize: '14.5px' } }, st.detail),
      h(
        'div',
        { class: 'stat-row' },
        h('div', { class: 'stat' }, h('div', { class: 'k' }, 'val loss'), h('div', { class: 'v' }, st.loss.toFixed(2))),
        h('div', { class: 'stat' }, h('div', { class: 'k' }, 'önceki adıma göre'), h('div', { class: 'v' }, before === null ? '—' : `${(st.loss - before).toFixed(2)}`)),
        h('div', { class: 'stat' }, h('div', { class: 'k' }, 'başlangıca göre'), h('div', { class: 'v' }, `${(st.loss - STAGES[0].loss).toFixed(2)}`))
      ),
      h('pre', { class: 'code-mini' }, st.code)
    );
  }
  render();
}

const HP_COLS = [
  { id: 'bigram', name: 'bigram.py' },
  { id: 'v2', name: 'Attention aşamaları' },
  { id: 'gpt', name: 'gpt.py' },
  { id: 'gpt3', name: 'GPT-3 175B' },
];
const HP_ROWS = [
  ['batch_size', ['32', '32', '64', '3.2M token']],
  ['block_size (context)', ['8', '8', '256', '2048']],
  ['learning_rate', ['1e-2', '1e-3', '3e-4', '0.6e-4']],
  ['max_iters', ['3000', '5000', '5000', '—']],
  ['n_embd (d_model)', ['— (C = 65)', '32', '384', '12288']],
  ['n_head', ['—', '4', '6', '96']],
  ['head_size', ['—', '8', '64', '128']],
  ['n_layer', ['—', '3', '6', '96']],
  ['dropout', ['—', '—', '0.2', '—']],
  ['vocab_size', ['65', '65', '65', '50257 (BPE)']],
  ['parameter', ['4.225', '~42K', '~10.8M', '175B']],
  ['eğitim verisi', ['~1M karakter', '~1M karakter', '~1M karakter (~300K BPE token)', '300B token']],
];

export function initHyperTable(el) {
  const body = widgetShell(el, {
    tag: 'Modül 5',
    title: 'Hyperparameter Karşılaştırma Tablosu',
    hint: 'Karşılaştırmak istediğiniz iki modeli seçin. Seçili sütunlar vurgulanır, iki model arasında değişen satırlar kalın görünür.',
  });
  const state = { pair: 'bigram-gpt' };
  const seg = segmented(
    [
      ['bigram-v2', 'bigram ↔ attention'],
      ['bigram-gpt', 'bigram ↔ gpt'],
      ['gpt-gpt3', 'gpt ↔ GPT-3'],
    ],
    state.pair,
    (v) => ((state.pair = v), render())
  );
  const host = h('div', { class: 'table-wrap', style: { margin: '0' } });
  body.append(h('div', { class: 'controls' }, seg), host);

  function render() {
    const [a, b] = state.pair.split('-');
    const ia = HP_COLS.findIndex((c) => c.id === a);
    const ib = HP_COLS.findIndex((c) => c.id === (b === 'gpt3' ? 'gpt3' : b));
    const tbl = h(
      'table',
      { class: 'hp-table' },
      h('thead', {}, h('tr', {}, h('th', {}, 'Hyperparameter'), ...HP_COLS.map((c, i) => h('th', { class: i === ia || i === ib ? 'hl' : '' }, c.name)))),
      h(
        'tbody',
        {},
        ...HP_ROWS.map(([name, vals]) =>
          h('tr', { class: vals[ia] !== vals[ib] ? 'changed' : '' }, h('td', {}, h('code', {}, name)), ...vals.map((v, i) => h('td', { class: `mono${i === ia || i === ib ? ' hl' : ''}`, style: { fontSize: '13.5px' } }, v)))
        )
      )
    );
    host.replaceChildren(tbl);
  }
  render();
}

export function initScaleBars(el) {
  const body = widgetShell(el, {
    tag: 'Ölçek',
    title: 'Log ölçekte büyüklük karşılaştırması',
    hint: 'Çubuklar logaritmik ölçektedir: her ızgara çizgisi 10 kat. Parameter sayısı ve eğitim token sayısı arasında geçiş yapın.',
  });
  const DATA = {
    params: [
      ['Bigram', 4225, '4.225'],
      ['Bu rehberin GPT\'si', 10788929, '10.8M'],
      ['GPT-2 (küçük)', 124e6, '124M'],
      ['GPT-2 (en büyük)', 1.5e9, '1.5B'],
      ['GPT-3', 175e9, '175B'],
    ],
    tokens: [
      ['Tiny Shakespeare (karakter)', 1115394, '1.1M'],
      ['Tiny Shakespeare (BPE)', 338025, '338K'],
      ['GPT-3 eğitim verisi', 300e9, '300B'],
      ['Modern LLM\'ler', 1e13, '10T+'],
    ],
  };
  const state = { kind: 'params' };
  const seg = segmented(
    [
      ['params', 'Parameter sayısı'],
      ['tokens', 'Eğitim token\'ı'],
    ],
    state.kind,
    (v) => ((state.kind = v), render())
  );
  const host = h('div', { class: 'bar-compare scale-bars' });
  const note = h('p', { class: 'muted', style: { fontSize: '13.5px', margin: '10px 0 0' } });
  body.append(h('div', { class: 'controls' }, seg), host, note);
  const colors = ['var(--c-tok)', 'var(--accent)', 'var(--c-ffn)', 'var(--c-norm)', 'var(--c-attn)'];

  function render() {
    const rows = DATA[state.kind];
    const lo = 3;
    const hi = 13.2;
    host.replaceChildren(
      ...rows.map(([name, v, label], i) =>
        h(
          'div',
          { class: 'row' },
          h('span', {}, name),
          h('div', { class: 'track', style: { height: '18px' } }, h('div', { class: 'fill', style: { width: `${((Math.log10(v) - lo) / (hi - lo)) * 100}%`, background: colors[i % colors.length] } })),
          h('span', { class: 'mono', style: { textAlign: 'right' } }, label)
        )
      )
    );
    note.textContent =
      state.kind === 'params'
        ? "GPT-3, bu rehberde eğittiğimiz modelden ~16.000 kat büyüktür. Mimari ise neredeyse aynıdır."
        : "GPT-3 ~300 milyar token ile eğitildi: Tiny Shakespeare'in BPE karşılığının ~1.000.000 katı.";
  }
  render();
}
