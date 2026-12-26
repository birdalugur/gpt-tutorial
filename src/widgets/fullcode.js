import hljs from 'highlight.js/lib/core';
import python from 'highlight.js/lib/languages/python';
import bigramSrc from '../../code/bigram.py?raw';
import gptSrc from '../../code/gpt.py?raw';
import { h } from './util.js';

hljs.registerLanguage('python', python);

const FILES = [
  ['gpt.py', gptSrc],
  ['bigram.py', bigramSrc],
];

export function initFullCode(el) {
  el.classList.add('full-code');
  const tabs = h('div', { class: 'tabs', role: 'tablist' });
  const codeEl = h('code', { class: 'hljs language-python' });
  const title = h('span', { class: 'code-title' });
  const dl = h('a', { class: 'copy-btn', style: { textDecoration: 'none', marginRight: '6px' }, download: '' }, 'İndir');
  const block = h(
    'figure',
    { class: 'code-block' },
    h('div', { class: 'code-head' }, title, h('span', {}, dl, h('button', { class: 'copy-btn', type: 'button', 'aria-label': 'Kodu kopyala' }, 'Kopyala'))),
    h('pre', {}, codeEl)
  );
  const buttons = FILES.map(([name], i) => {
    const b = h('button', { type: 'button', role: 'tab', 'aria-selected': String(i === 0) }, name);
    b.addEventListener('click', () => show(i));
    tabs.appendChild(b);
    return b;
  });
  el.append(tabs, block);

  function show(i) {
    const [name, src] = FILES[i];
    buttons.forEach((b, j) => b.setAttribute('aria-selected', String(i === j)));
    codeEl.innerHTML = hljs.highlight(src, { language: 'python' }).value;
    const lines = src.split('\n').length;
    title.textContent = `code/${name} · ${lines} satır`;
    dl.href = `./code/${name}`;
    dl.setAttribute('download', name);
  }
  show(0);
}
