import '@fontsource-variable/inter';
import '@fontsource-variable/jetbrains-mono';
import 'katex/dist/katex.min.css';
import './styles.css';

import { initTokenizer } from './widgets/tokenizer.js';
import { initBatchViz } from './widgets/batch.js';
import { initBigramGen } from './widgets/bigramgen.js';
import { initMatmul } from './widgets/matmul.js';
import { initAttentionLab } from './widgets/attention.js';
import { initExplorer } from './widgets/explorer.js';
import { initNormCompare, initDropout } from './widgets/norm.js';
import { initLossChart, initHyperTable, initScaleBars } from './widgets/loss.js';
import { initFullCode } from './widgets/fullcode.js';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

function toast(msg) {
  const t = $('#toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove('show'), 1600);
}

function initTheme() {
  $('#theme-toggle').addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try {
      localStorage.setItem('gpt-tutorial-theme', next);
    } catch (e) {
      /* depolama kapalı olabilir */
    }
    document.dispatchEvent(new CustomEvent('themechange'));
  });
}

function slugify(text) {
  const map = { ç: 'c', ğ: 'g', ı: 'i', İ: 'i', ö: 'o', ş: 's', ü: 'u' };
  return text
    .toLowerCase()
    .replace(/[çğıİöşü]/g, (c) => map[c] || c)
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '');
}

function initToc() {
  const nav = $('#toc');
  const headings = $$('.content section h2, .content section h3[data-toc]');
  const used = new Set();
  const ol = document.createElement('ol');
  let currentSub = null;
  for (const h of headings) {
    if (!h.id) {
      let id = slugify(h.dataset.toc || h.textContent);
      while (used.has(id)) id += '-x';
      h.id = id;
    }
    used.add(h.id);
    const li = document.createElement('li');
    li.className = h.tagName === 'H2' ? 'toc-h2' : 'toc-h3';
    const a = document.createElement('a');
    a.href = `#${h.id}`;
    a.textContent = h.dataset.toc || h.textContent;
    li.appendChild(a);
    if (h.tagName === 'H2') {
      ol.appendChild(li);
      currentSub = document.createElement('ol');
      li.appendChild(currentSub);
    } else if (currentSub) {
      currentSub.appendChild(li);
    } else {
      ol.appendChild(li);
    }
  }
  nav.appendChild(ol);

  const links = new Map($$('#toc a').map((a) => [a.getAttribute('href').slice(1), a]));
  let activeId = null;
  const setActive = (id) => {
    if (id === activeId) return;
    activeId = id;
    links.forEach((a) => a.classList.remove('active'));
    const a = links.get(id);
    if (a) {
      a.classList.add('active');
      const sb = $('#sidebar');
      const r = a.getBoundingClientRect();
      const sr = sb.getBoundingClientRect();
      if (r.top < sr.top + 40 || r.bottom > sr.bottom - 40) {
        sb.scrollTo({ top: sb.scrollTop + r.top - sr.top - sr.height / 2, behavior: 'smooth' });
      }
    }
  };
  const onScroll = () => {
    const offset = 120;
    let current = headings[0]?.id;
    for (const h of headings) {
      if (h.getBoundingClientRect().top - offset <= 0) current = h.id;
      else break;
    }
    setActive(current);
  };

  const bar = $('#progress-bar');
  const toTop = $('#to-top');
  let ticking = false;
  window.addEventListener(
    'scroll',
    () => {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(() => {
        const max = document.documentElement.scrollHeight - window.innerHeight;
        bar.style.width = `${max > 0 ? (window.scrollY / max) * 100 : 0}%`;
        toTop.classList.toggle('show', window.scrollY > 900);
        onScroll();
        ticking = false;
      });
    },
    { passive: true }
  );
  onScroll();
  toTop.addEventListener('click', () => window.scrollTo({ top: 0 }));

  const toggle = $('#toc-toggle');
  const close = () => {
    document.body.classList.remove('toc-open');
    toggle.setAttribute('aria-expanded', 'false');
  };
  toggle.addEventListener('click', () => {
    const open = document.body.classList.toggle('toc-open');
    toggle.setAttribute('aria-expanded', String(open));
  });
  $('#sidebar-backdrop').addEventListener('click', close);
  nav.addEventListener('click', (e) => {
    if (e.target.closest('a')) close();
  });
}

function initCopyButtons() {
  document.addEventListener('click', async (e) => {
    const btn = e.target.closest('.copy-btn');
    if (!btn) return;
    const code = btn.closest('.code-block').querySelector('code').innerText;
    try {
      await navigator.clipboard.writeText(code);
    } catch (err) {
      const ta = document.createElement('textarea');
      ta.value = code;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
    }
    btn.textContent = 'Kopyalandı ✓';
    btn.classList.add('copied');
    toast('Kod panoya kopyalandı');
    setTimeout(() => {
      btn.textContent = 'Kopyala';
      btn.classList.remove('copied');
    }, 1500);
  });
}

const widgets = {
  tokenizer: initTokenizer,
  batch: initBatchViz,
  'bigram-gen': initBigramGen,
  matmul: initMatmul,
  'attention-lab': initAttentionLab,
  explorer: initExplorer,
  'norm-compare': initNormCompare,
  dropout: initDropout,
  'loss-chart': initLossChart,
  'hyper-table': initHyperTable,
  'scale-bars': initScaleBars,
  'full-code': initFullCode,
};

function initWidgets() {
  for (const el of $$('[data-widget]')) {
    const fn = widgets[el.dataset.widget];
    if (!fn) continue;
    try {
      fn(el);
    } catch (err) {
      console.error(`Widget başlatılamadı: ${el.dataset.widget}`, err);
    }
  }
}

initTheme();
initToc();
initCopyButtons();
initWidgets();
