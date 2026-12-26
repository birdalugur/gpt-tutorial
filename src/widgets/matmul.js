import { h, segmented, widgetShell, fmt } from './util.js';

const MODES = [
  ['ones', 'torch.ones'],
  ['tril', 'torch.tril'],
  ['norm', 'tril / satır toplamı'],
];

function makeA(mode, n) {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => {
      if (mode === 'ones') return 1;
      if (j > i) return 0;
      return mode === 'tril' ? 1 : 1 / (i + 1);
    })
  );
}

const fracLabel = (v) => {
  if (v === 0 || v === 1) return String(v);
  const inv = Math.round(1 / v);
  if (Math.abs(1 / inv - v) < 1e-9) return `1/${inv}`;
  return fmt(v, 2);
};

export function initMatmul(el) {
  const body = widgetShell(el, {
    tag: 'Mini lab',
    title: 'Matris çarpımı hilesi: a @ b ile ağırlıklı toplama',
    hint: "a matrisinin türünü seçin ve c'nin bir hücresine tıklayın. O hücrenin a'nın hangi satırı ile b'nin hangi sütununun dot product'ı olduğunu görün.",
  });
  const state = { mode: 'ones', sel: [1, 0], B: [[2, 7], [6, 4], [6, 5]] };
  const n = 3;

  const seg = segmented(MODES, state.mode, (v) => ((state.mode = v), render()));
  const shuffle = h(
    'button',
    {
      type: 'button',
      class: 'btn',
      onclick: () => {
        state.B = Array.from({ length: n }, () => [0, 0].map(() => Math.floor(Math.random() * 10)));
        render();
      },
    },
    "🎲 b'yi karıştır"
  );
  const matsEl = h('div', { class: 'matrix-wrap' });
  const explain = h('pre', { class: 'code-mini' });
  body.append(h('div', { class: 'controls' }, h('span', { class: 'control' }, 'a ='), seg, shuffle), matsEl, explain);

  function matrix(M, opts = {}) {
    const rows = M.length;
    const cols = M[0].length;
    const g = h('div', { class: 'matrix', style: { gridTemplateColumns: `repeat(${cols}, auto)` } });
    for (let i = 0; i < rows; i++)
      for (let j = 0; j < cols; j++) {
        const v = M[i][j];
        const hl = opts.hl ? opts.hl(i, j) : false;
        const c = h(
          'div',
          {
            class: `m${hl ? ' sel' : ''}`,
            style: { background: hl ? 'color-mix(in srgb, var(--c-attn) 18%, var(--bg-elev))' : 'var(--bg-soft)', cursor: opts.onClick ? 'pointer' : 'default' },
          },
          opts.label ? opts.label(v) : fmt(v, 2)
        );
        if (opts.onClick) c.addEventListener('click', () => opts.onClick(i, j));
        g.appendChild(c);
      }
    return h('div', {}, h('div', { class: 'mono muted', style: { fontSize: '12px', marginBottom: '4px' } }, opts.title), g);
  }

  function render() {
    seg.set(state.mode);
    const A = makeA(state.mode, n);
    const B = state.B;
    const C = A.map((row) => [0, 1].map((j) => row.reduce((s, a, k) => s + a * B[k][j], 0)));
    const [si, sj] = state.sel;
    matsEl.replaceChildren(
      h(
        'div',
        { class: 'matrix-row' },
        matrix(A, { title: 'a (3×3)', label: fracLabel, hl: (i) => i === si }),
        h('span', { class: 'op' }, '@'),
        matrix(B, { title: 'b (3×2)', label: (v) => String(v), hl: (_, j) => j === sj }),
        h('span', { class: 'op' }, '='),
        matrix(C, { title: 'c (3×2) · tıklayın', hl: (i, j) => i === si && j === sj, onClick: (i, j) => ((state.sel = [i, j]), render()) })
      )
    );
    const terms = A[si].map((a, k) => `${fracLabel(a)}·${B[k][sj]}`).join(' + ');
    const desc =
      state.mode === 'ones'
        ? "a'nın satırı tamamen 1: b'nin sütun TOPLAMI (her satır aynı)."
        : state.mode === 'tril'
          ? `alt üçgen: yalnızca ilk ${si + 1} satırın TOPLAMI (geçmiş + şimdi).`
          : `normalize alt üçgen: ilk ${si + 1} satırın ORTALAMASI.`;
    explain.textContent = `c[${si}, ${sj}] = a[${si}, :] · b[:, ${sj}] = ${terms} = ${fmt(C[si][sj], 2)}\n${desc}`;
  }

  render();
}
