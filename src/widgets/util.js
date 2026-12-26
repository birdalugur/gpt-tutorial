export const VOCAB = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz".split('');
export const STOI = Object.fromEntries(VOCAB.map((c, i) => [c, i]));

export const SHAKESPEARE = `First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.

First Citizen:
First, you know Caius Marcius is chief enemy to the people.

All:
We know't, we know't.

First Citizen:
Let us kill him, and we'll have corn at our own price.
Is't a verdict?

All:
No more talking on't; let it be done: away, away!

Second Citizen:
One word, good citizens.

First Citizen:
We are accounted poor citizens, the patricians good.
What authority surfeits on would relieve us: if they
would yield us but the superfluity, while it were
wholesome, we might guess they relieved us humanely;
but they think we are too dear: the leanness that
afflicts us, the object of our misery, is as an
inventory to particularise their abundance; our
sufferance is a gain to them Let us revenge this with
our pikes, ere we become rakes: for the gods know I
speak this in hunger for bread, not in thirst for revenge.

Second Citizen:
Would you proceed especially against Caius Marcius?

All:
Against him first: he's a very dog to the commonalty.

Second Citizen:
Consider you what services he has done for his country?

First Citizen:
Very well; and could be content to give him good
report fort, but that he pays himself with being proud.

Second Citizen:
Nay, but speak not maliciously.

First Citizen:
I say unto you, what he hath done famously, he did
it to that end: though soft-conscienced men can be
content to say it was for his country he did it to
please his mother and to be partly proud; which he
is, even till the altitude of his virtue.

Second Citizen:
What he cannot help in his nature, you account a
vice in him. You must in no way say he is covetous.

First Citizen:
If I must not, I need not be barren of accusations;
he hath faults, with surplus, to tire in repetition.
What shouts are these? The other side o' the city
is risen: why stay we prating here? to the Capitol!

All:
Come, come.

First Citizen:
Soft! who comes here?

Second Citizen:
Worthy Menenius Agrippa; one that hath always loved
the people.

First Citizen:
He's one honest enough: would all the rest were so!
`;

export function showChar(c) {
  if (c === '\n') return '⏎';
  if (c === ' ') return '␣';
  if (c === '\t') return '⇥';
  return c;
}

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randnFactory(rng) {
  return () => {
    let u = 0;
    let v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
}

export function randMatrix(rows, cols, randn, scale = 1) {
  return Array.from({ length: rows }, () => Array.from({ length: cols }, () => randn() * scale));
}

export function matmul(A, B) {
  const n = A.length;
  const m = B[0].length;
  const k = B.length;
  const out = Array.from({ length: n }, () => new Array(m).fill(0));
  for (let i = 0; i < n; i++)
    for (let j = 0; j < m; j++) {
      let s = 0;
      for (let t = 0; t < k; t++) s += A[i][t] * B[t][j];
      out[i][j] = s;
    }
  return out;
}

export function transpose(A) {
  return A[0].map((_, j) => A.map((row) => row[j]));
}

export function softmax(row) {
  const finite = row.filter((v) => v !== -Infinity);
  const max = finite.length ? Math.max(...finite) : 0;
  const exps = row.map((v) => (v === -Infinity ? 0 : Math.exp(v - max)));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

export function variance(arr) {
  const m = arr.reduce((a, b) => a + b, 0) / arr.length;
  return arr.reduce((a, b) => a + (b - m) ** 2, 0) / arr.length;
}

export function fmt(v, d = 2) {
  if (v === -Infinity) return '-inf';
  if (v === Infinity) return 'inf';
  const s = v.toFixed(d);
  return s === `-${(0).toFixed(d)}` ? (0).toFixed(d) : s;
}

function cssRgb(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// 0..1 arası değeri tema renklerine göre ısı haritası rengine çevirir
export function heat(t) {
  const a = cssRgb('--heat-0').split(',').map(Number);
  const b = cssRgb('--heat-1').split(',').map(Number);
  const x = Math.max(0, Math.min(1, t));
  const c = a.map((v, i) => Math.round(v + (b[i] - v) * x));
  return `rgb(${c.join(',')})`;
}

export function textOn(t) {
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  if (dark) return 'var(--fg)';
  return t > 0.55 ? '#fff' : 'var(--fg)';
}

// işaretli değerler için mavi-kırmızı ısı rengi (diverging)
export function diverge(v, maxAbs) {
  const t = Math.max(-1, Math.min(1, v / (maxAbs || 1)));
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  const base = dark ? [21, 27, 36] : [248, 247, 243];
  const pos = dark ? [251, 113, 133] : [225, 29, 72];
  const neg = dark ? [96, 165, 250] : [37, 99, 235];
  const target = t >= 0 ? pos : neg;
  const a = Math.abs(t);
  const c = base.map((b, i) => Math.round(b + (target[i] - b) * a));
  return `rgb(${c.join(',')})`;
}

export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'html') el.innerHTML = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.appendChild(typeof c === 'string' || typeof c === 'number' ? document.createTextNode(String(c)) : c);
  }
  return el;
}

export function segmented(options, value, onChange) {
  const wrap = h('div', { class: 'seg', role: 'group' });
  const buttons = options.map(([val, label]) => {
    const b = h('button', { type: 'button', 'aria-pressed': String(val === value) }, label);
    b.addEventListener('click', () => {
      buttons.forEach((x) => x.setAttribute('aria-pressed', 'false'));
      b.setAttribute('aria-pressed', 'true');
      onChange(val);
    });
    return b;
  });
  buttons.forEach((b) => wrap.appendChild(b));
  wrap.set = (val) => {
    options.forEach(([v], i) => buttons[i].setAttribute('aria-pressed', String(v === val)));
  };
  return wrap;
}

export function slider({ label, min, max, step = 1, value, onInput, format = (v) => v }) {
  const out = h('output', {}, format(value));
  const input = h('input', { type: 'range', min, max, step, value, 'aria-label': label });
  input.addEventListener('input', () => {
    const v = Number(input.value);
    out.textContent = format(v);
    onInput(v);
  });
  const wrap = h('label', { class: 'control' }, h('span', {}, label), input, out);
  wrap.input = input;
  wrap.setValue = (v) => {
    input.value = v;
    out.textContent = format(v);
  };
  return wrap;
}

export function widgetShell(el, { tag = 'İnteraktif', title, hint }) {
  el.classList.add('widget');
  el.innerHTML = '';
  const head = h('div', { class: 'widget-head' }, h('span', { class: 'tag' }, tag), h('h4', {}, title));
  const body = h('div', { class: 'widget-body' });
  if (hint) body.appendChild(h('p', { class: 'hint' }, hint));
  el.append(head, body);
  return body;
}

export function onThemeChange(fn) {
  document.addEventListener('themechange', fn);
}
