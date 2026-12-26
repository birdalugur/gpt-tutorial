import { h, segmented, widgetShell } from './util.js';

const CONFIGS = {
  toy: { name: 'Oyuncak', B: 4, T: 8, C: 32, nh: 4, L: 3, V: 65, p: 0 },
  scaled: { name: 'Ölçeklenmiş', B: 64, T: 256, C: 384, nh: 6, L: 6, V: 65, p: 0.2 },
};

const NS = 'http://www.w3.org/2000/svg';
const svgEl = (tag, attrs = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

function nodes(c) {
  const hs = c.C / c.nh;
  const sh = (...d) => `(${d.join(', ')})`;
  const BTC = sh(c.B, c.T, c.C);
  return [
    { id: 'idx', label: 'idx', cls: 'k-accent', title: 'Girdi: token ID\'leri', role: "get_batch ile örneklenen integer token dizileri. Her satır bağımsız bir chunk'tır.", inp: '—', out: sh(c.B, c.T), params: 0, code: "xb, yb = get_batch('train')  # (B, T) integer tensor" },
    { id: 'tok', label: 'Token Embedding', cls: 'k-tok', title: 'Token embedding', role: "Her token ID'si, öğrenilen bir lookup table'dan n_embd boyutlu bir vektör çeker. Token'ın kimliğini kodlar.", inp: sh(c.B, c.T), out: BTC, params: c.V * c.C, code: 'self.token_embedding_table = nn.Embedding(vocab_size, n_embd)\ntok_emb = self.token_embedding_table(idx)  # (B, T, C)' },
    { id: 'pos', label: 'Position Embedding', cls: 'k-pos', title: 'Position embedding', role: 'Her konum (0..T-1) için öğrenilen bir vektör. Attention set üzerinde çalıştığı için konum bilgisini bu katman sağlar.', inp: `(${c.T},) arange`, out: sh(c.T, c.C), params: c.T * c.C, code: 'self.position_embedding_table = nn.Embedding(block_size, n_embd)\npos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (T, C)' },
    { id: 'add0', label: 'tok_emb + pos_emb', cls: 'k-res', title: 'Embedding toplamı', role: '(B, T, C) + (T, C): broadcasting ile position embedding batch boyunca yayılır. Sonuç, residual stream\'in başlangıcıdır.', inp: `${BTC} + ${sh(c.T, c.C)}`, out: BTC, params: 0, code: 'x = tok_emb + pos_emb  # (B, T, C)' },
    { id: 'ln1', label: 'LayerNorm (ln1)', cls: 'k-norm', block: true, title: 'Pre-norm LayerNorm 1', role: 'Her token vektörünü kendi içinde (C boyutu üzerinden) sıfır ortalama / birim varyansa normalize eder, ardından öğrenilen γ, β uygular.', inp: BTC, out: BTC, params: 2 * c.C, code: 'self.ln1 = nn.LayerNorm(n_embd)\nh = self.ln1(x)' },
    { id: 'heads', label: `${c.nh} × Head (hs=${hs})`, cls: 'k-head', block: true, title: 'Self-attention head\'leri', role: `Her head kendi query, key ve value projeksiyonlarını yapar, (T, T) affinity matrisini hesaplar, geleceği maskeler ve value'ları toplar. ${c.nh} head paralel çalışır: n_embd / n_head = ${hs}.`, inp: BTC, out: `${c.nh} × ${sh(c.B, c.T, hs)}`, params: 3 * c.C * c.C, code: `k = self.key(x); q = self.query(x)          # (B, T, ${hs})\nwei = q @ k.transpose(-2, -1) * ${hs}**-0.5   # (B, T, T) = (${c.B}, ${c.T}, ${c.T})\nwei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))\nwei = F.softmax(wei, dim=-1)${c.p ? '\nwei = self.dropout(wei)' : ''}\nout = wei @ self.value(x)                     # (B, T, ${hs})` },
    { id: 'concat', label: 'concat + proj', cls: 'k-attn', block: true, title: 'Concat ve projection', role: `Head çıktıları channel boyutunda birleştirilir (${c.nh} × ${hs} = ${c.C}) ve bir linear projection ile residual pathway'e geri taşınır.${c.p ? ' Ardından dropout uygulanır.' : ''}`, inp: `${c.nh} × ${sh(c.B, c.T, hs)}`, out: BTC, params: c.C * c.C + c.C, code: `out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, ${c.C})\nout = ${c.p ? 'self.dropout(self.proj(out))' : 'self.proj(out)'}` },
    { id: 'add1', label: '+ residual', cls: 'k-res', block: true, title: 'Residual connection 1', role: 'Attention çıktısı residual stream\'e eklenir. Toplama, backward pass\'te gradient\'i engelsiz geçirir (gradient superhighway).', inp: `${BTC} + ${BTC}`, out: BTC, params: 0, code: 'x = x + self.sa(self.ln1(x))' },
    { id: 'ln2', label: 'LayerNorm (ln2)', cls: 'k-norm', block: true, title: 'Pre-norm LayerNorm 2', role: 'Feedforward\'a girmeden önce token başına normalizasyon.', inp: BTC, out: BTC, params: 2 * c.C, code: 'self.ln2 = nn.LayerNorm(n_embd)' },
    { id: 'ffn1', label: `Linear C→4C + ReLU`, cls: 'k-ffn', block: true, title: 'FeedForward: genişletme', role: `Her token bağımsız olarak ${c.C} → ${4 * c.C} boyuta genişletilir ve ReLU uygulanır. Bu aşama, toplanan bilgi üzerinde "düşünme" (computation) adımıdır.`, inp: BTC, out: sh(c.B, c.T, 4 * c.C), params: c.C * 4 * c.C + 4 * c.C, code: 'nn.Linear(n_embd, 4 * n_embd),\nnn.ReLU(),' },
    { id: 'ffn2', label: 'Linear 4C→C', cls: 'k-ffn', block: true, title: 'FeedForward: projection', role: `Gizli katman tekrar ${c.C} boyuta indirilir.${c.p ? ' Residual\'a dönmeden önce dropout uygulanır.' : ''}`, inp: sh(c.B, c.T, 4 * c.C), out: BTC, params: 4 * c.C * c.C + c.C, code: `nn.Linear(4 * n_embd, n_embd),${c.p ? '\nnn.Dropout(dropout),' : ''}` },
    { id: 'add2', label: '+ residual', cls: 'k-res', block: true, title: 'Residual connection 2', role: 'FeedForward çıktısı residual stream\'e eklenir. Blok çıktısı girdisiyle aynı şekle sahiptir, bu yüzden bloklar art arda dizilebilir.', inp: `${BTC} + ${BTC}`, out: BTC, params: 0, code: 'x = x + self.ffwd(self.ln2(x))' },
    { id: 'lnf', label: 'LayerNorm (ln_f)', cls: 'k-norm', title: 'Son LayerNorm', role: 'Tüm bloklardan sonra, vocabulary\'ye decode etmeden hemen önce uygulanan son normalizasyon.', inp: BTC, out: BTC, params: 2 * c.C, code: 'self.ln_f = nn.LayerNorm(n_embd)\nx = self.ln_f(x)' },
    { id: 'head', label: 'lm_head', cls: 'k-head', title: 'Language modeling head', role: 'Her token vektörünü vocabulary boyutunda logits\'e çeviren linear katman.', inp: BTC, out: sh(c.B, c.T, c.V), params: c.C * c.V + c.V, code: 'self.lm_head = nn.Linear(n_embd, vocab_size)\nlogits = self.lm_head(x)  # (B, T, vocab_size)' },
    { id: 'loss', label: 'cross_entropy', cls: 'k-accent', title: 'Loss', role: 'Logits (B·T, C) biçimine açılır ve hedeflerle cross-entropy hesaplanır. Üretimde ise son adımın logits\'ine softmax uygulanıp örnekleme yapılır.', inp: `${sh(c.B * c.T, c.V)} + ${sh(c.B * c.T)}`, out: 'skaler', params: 0, code: 'logits = logits.view(B*T, C)\ntargets = targets.view(B*T)\nloss = F.cross_entropy(logits, targets)' },
  ];
}

function fmtInt(n) {
  return n.toLocaleString('tr-TR');
}

export function initExplorer(el) {
  const body = widgetShell(el, {
    tag: 'Modül 4',
    title: 'Transformer Block & Tensor Shape Gezgini',
    hint: 'Soldaki mimaride bir katmana tıklayın (veya klavyeyle Tab + Enter). Sağda o katmanın görevi, giriş/çıkış tensor boyutları, parameter sayısı ve PyTorch kodu görünür.',
  });
  const state = { cfg: 'toy', sel: 'heads' };
  const seg = segmented(
    [
      ['toy', 'Oyuncak · n_embd=32, n_head=4, n_layer=3'],
      ['scaled', 'Ölçeklenmiş · n_embd=384, n_head=6, n_layer=6'],
    ],
    state.cfg,
    (v) => ((state.cfg = v), render())
  );
  const totalEl = h('div', { class: 'stat-row' });
  const svgHost = h('div');
  const info = h('div', { class: 'explorer-info' });
  body.append(h('div', { class: 'controls' }, seg), totalEl, h('div', { class: 'explorer' }, svgHost, info));

  function render() {
    const c = CONFIGS[state.cfg];
    const list = nodes(c);
    const W = 320;
    const gap = 40;
    const bh = 30;
    let y = 10;
    const svg = svgEl('svg', { viewBox: `0 0 ${W} ${list.length * gap + 40}`, class: 'dg', role: 'group', 'aria-label': 'GPT mimarisi' });
    const firstBlock = list.findIndex((n) => n.block);
    const lastBlock = list.length - 1 - [...list].reverse().findIndex((n) => n.block);
    const pos = [];
    list.forEach((n, i) => {
      if (i === firstBlock) y += 14;
      pos.push(y);
      y += gap;
      if (i === lastBlock) y += 14;
    });
    svg.appendChild(svgEl('rect', { x: 16, y: pos[firstBlock] - 18, width: W - 32, height: pos[lastBlock] - pos[firstBlock] + bh + 30, rx: 12, class: 'frame' }));
    svg.appendChild(svgEl('text', { x: W - 24, y: pos[firstBlock] - 4, 'text-anchor': 'end', class: 't-xs', fill: 'var(--accent)', style: 'fill: var(--accent); font-weight:700' }, `Block × ${c.L}`));
    list.forEach((n, i) => {
      if (i < list.length - 1) svg.appendChild(svgEl('line', { x1: W / 2, y1: pos[i] + bh, x2: W / 2, y2: pos[i + 1], class: 'line' }));
    });
    list.forEach((n, i) => {
      const g = svgEl('g', { class: `node${n.id === state.sel ? ' active' : ''}`, tabindex: 0, role: 'button', 'aria-label': n.title });
      const bw = n.block ? W - 80 : W - 60;
      g.appendChild(svgEl('rect', { x: (W - bw) / 2, y: pos[i], width: bw, height: bh, rx: 8, class: n.cls }));
      g.appendChild(svgEl('text', { x: W / 2, y: pos[i] + 19.5, 'text-anchor': 'middle', class: 't-sm' }, n.label));
      const pick = () => {
        state.sel = n.id;
        render();
        svgHost.querySelector(`[aria-label="${CSS.escape(n.title)}"]`)?.focus({ preventScroll: true });
      };
      g.addEventListener('click', pick);
      g.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          pick();
        }
      });
      svg.appendChild(g);
    });
    svgHost.replaceChildren(svg);

    const n = list.find((x) => x.id === state.sel) || list[0];
    const perBlock = list.filter((x) => x.block).reduce((s, x) => s + x.params, 0);
    const total = list.filter((x) => !x.block).reduce((s, x) => s + x.params, 0) + perBlock * c.L;
    totalEl.replaceChildren(
      ...[
        ['Toplam parameter', fmtInt(total), total > 1e6 ? `≈ ${(total / 1e6).toFixed(2)}M` : `≈ ${(total / 1e3).toFixed(1)}K`],
        ['Blok başına', fmtInt(perBlock), `× ${c.L} blok`],
        ['head_size', String(c.C / c.nh), `${c.C} / ${c.nh}`],
        ['dropout', String(c.p), c.p ? 'eğitimde' : 'yok'],
      ].map(([k, v, s]) => h('div', { class: 'stat' }, h('div', { class: 'k' }, k), h('div', { class: 'v' }, v, h('small', {}, ` ${s}`))))
    );
    info.replaceChildren(
      h('h5', {}, n.title),
      h('p', { class: 'role' }, n.role),
      h('div', { class: 'shape-flow' }, h('span', { class: 'shape-tag in' }, `giriş ${n.inp}`), h('span', { class: 'op' }, '→'), h('span', { class: 'shape-tag out' }, `çıkış ${n.out}`)),
      h('div', { class: 'muted', style: { fontSize: '14px' } }, n.params ? `Parameter: ${fmtInt(n.params)}${n.block ? ` (blok başına; toplam ${fmtInt(n.params * c.L)})` : ''}` : 'Öğrenilen parameter yok'),
      h('pre', { class: 'code-mini' }, n.code)
    );
  }

  render();
}
