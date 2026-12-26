import { VOCAB, STOI, h, showChar, widgetShell } from './util.js';

const PRESETS = [
  ['hii there', 'hii there'],
  ['Shakespeare', 'First Citizen:\nBefore we proceed any further, hear me speak.'],
  ['Türkçe', 'Merhaba dünya! Çığ gibi büyüyen öğrenme.'],
  ['Uzun kelimeler', 'internationalization and tokenization are extraordinarily interesting'],
];

let bpePromise = null;
function loadBpe() {
  if (!bpePromise) bpePromise = import('gpt-tokenizer/encoding/r50k_base');
  return bpePromise;
}

export function initTokenizer(el) {
  const body = widgetShell(el, {
    tag: 'Modül 1',
    title: 'Character-Level Tokenizer & BPE Karşılaştırıcı',
    hint: "Bir metin yazın. Tiny Shakespeare'in 65 karakterlik vocabulary'sine göre encode/decode sonucunu ve aynı metnin GPT-2 BPE tokenizer'ı (50.257 token) ile kaç parçaya bölündüğünü canlı izleyin.",
  });

  const textarea = h('textarea', { rows: 3, 'aria-label': 'Tokenize edilecek metin', spellcheck: 'false' });
  textarea.value = 'hii there';
  const presetSeg = h(
    'div',
    { class: 'controls' },
    h('span', { class: 'control' }, 'Örnekler:'),
    ...PRESETS.map(([label, text]) =>
      h(
        'button',
        {
          type: 'button',
          class: 'btn',
          onclick: () => {
            textarea.value = text;
            update();
          },
        },
        label
      )
    )
  );

  const vocabEl = h('div', { class: 'vocab', 'aria-label': 'Vocabulary' });
  const vocabSpans = VOCAB.map((c, i) => {
    const s = h('span', { title: `id ${i}` }, showChar(c));
    vocabEl.appendChild(s);
    return s;
  });

  const charChips = h('div', { class: 'chips' });
  const encodeOut = h('pre', { class: 'code-mini' });
  const decodeOut = h('div', { class: 'mono', style: { marginTop: '8px', fontSize: '14px' } });
  const bpeChips = h('div', { class: 'chips' });
  const bpeIds = h('pre', { class: 'code-mini' });
  const bars = h('div', { class: 'bar-compare' });
  const stats = h('div', { class: 'stat-row' });

  body.append(
    presetSeg,
    textarea,
    h('div', { class: 'panel' }, h('p', { class: 'panel-title' }, 'Vocabulary · 65 karakter (kullanılanlar vurgulu)'), vocabEl),
    h(
      'div',
      { class: 'grid-2' },
      h(
        'div',
        { class: 'panel' },
        h('p', { class: 'panel-title' }, 'Karakter listesi ve integer ID'),
        charChips,
        h('p', { class: 'panel-title', style: { marginTop: '12px' } }, 'encode(metin)'),
        encodeOut,
        h('p', { class: 'panel-title', style: { marginTop: '12px' } }, 'decode(encode(metin)) doğrulaması'),
        decodeOut
      ),
      h(
        'div',
        { class: 'panel' },
        h('p', { class: 'panel-title' }, 'GPT-2 BPE parçaları (subword)'),
        bpeChips,
        h('p', { class: 'panel-title', style: { marginTop: '12px' } }, 'BPE token ID'),
        bpeIds
      )
    ),
    h('div', { class: 'panel' }, h('p', { class: 'panel-title' }, 'Sequence length karşılaştırması'), bars, stats)
  );

  let bpe = null;
  let seq = 0;

  function renderBars(nChar, nBpe) {
    const max = Math.max(nChar, nBpe ?? 0, 1);
    const row = (label, n, color) =>
      h(
        'div',
        { class: 'row' },
        h('span', {}, label),
        h('div', { class: 'track' }, h('div', { class: 'fill', style: { width: `${(n / max) * 100}%`, background: color } })),
        h('span', { class: 'mono', style: { textAlign: 'right' } }, String(n))
      );
    bars.replaceChildren(
      row('Karakter (|V|=65)', nChar, 'var(--c-tok)'),
      nBpe === null ? h('div', { class: 'muted' }, 'BPE tokenizer yükleniyor…') : row('BPE (|V|=50.257)', nBpe, 'var(--c-attn)')
    );
    const stat = (k, v, small = '') => h('div', { class: 'stat' }, h('div', { class: 'k' }, k), h('div', { class: 'v' }, v, small ? h('small', {}, ` ${small}`) : null));
    stats.replaceChildren(
      stat('Karakter token', String(nChar)),
      stat('BPE token', nBpe === null ? '…' : String(nBpe)),
      stat('Sıkıştırma oranı', nBpe ? (nChar / nBpe).toFixed(2) : '—', 'karakter / BPE token'),
      stat('Codebook büyüklüğü', '65 → 50.257')
    );
  }

  function update() {
    const text = textarea.value;
    const chars = [...text];
    const used = new Set();
    const unknown = new Set();
    charChips.replaceChildren(
      ...chars.slice(0, 400).map((c) => {
        const id = STOI[c];
        if (id === undefined) unknown.add(c);
        else used.add(id);
        return h('span', { class: `chip${id === undefined ? ' unk' : ''}`, title: id === undefined ? "vocabulary'de yok" : `id ${id}` }, showChar(c), h('span', { class: 'id' }, id === undefined ? '?' : String(id)));
      })
    );
    if (chars.length > 400) charChips.appendChild(h('span', { class: 'muted' }, ` … +${chars.length - 400}`));
    vocabSpans.forEach((s, i) => s.classList.toggle('used', used.has(i)));

    const ids = chars.map((c) => (STOI[c] === undefined ? null : STOI[c]));
    const valid = ids.filter((i) => i !== null);
    encodeOut.textContent = `[${ids.map((i) => (i === null ? '?' : i)).join(', ')}]`;
    const decoded = valid.map((i) => VOCAB[i]).join('');
    decodeOut.replaceChildren();
    if (unknown.size) {
      decodeOut.append(
        h('span', { class: 'bad-text' }, '✗ KeyError: '),
        `vocabulary'de olmayan karakter(ler): ${[...unknown].map((c) => `'${c}'`).join(' ')}. `,
        h('span', { class: 'muted' }, "Tiny Shakespeare yalnızca İngilizce harfler içerir; Türkçe karakterler encode edilemez.")
      );
    } else {
      decodeOut.append(h('span', { class: 'ok-text' }, decoded === text ? '✓ decode(encode(s)) == s' : '✗ eşleşmedi'), `  →  "${decoded.replace(/\n/g, '⏎')}"`);
    }

    if (!bpe) renderBars(chars.length, null);
    const my = ++seq;
    (bpe ? Promise.resolve(bpe) : loadBpe())
      .then((mod) => {
        bpe = mod;
        if (my !== seq) return;
        const toks = mod.encode(text);
        bpeChips.replaceChildren(
          ...toks.slice(0, 300).map((t, i) =>
            h(
              'span',
              {
                class: 'chip bpe',
                title: `id ${t}`,
                style: { background: `hsl(${(i * 47) % 360} 70% ${document.documentElement.dataset.theme === 'dark' ? '22%' : '92%'})` },
              },
              mod.decode([t]).replace(/ /g, '␣').replace(/\n/g, '⏎'),
              h('span', { class: 'id' }, String(t))
            )
          )
        );
        bpeIds.textContent = `[${toks.join(', ')}]`;
        renderBars(chars.length, toks.length);
      })
      .catch((err) => {
        console.error(err);
        bars.appendChild(h('div', { class: 'bad-text' }, 'BPE tokenizer yüklenemedi.'));
      });
  }

  textarea.addEventListener('input', update);
  update();
}
