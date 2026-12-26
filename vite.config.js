import { defineConfig } from 'vite';
import fs from 'node:fs';
import path from 'node:path';
import katex from 'katex';
import hljs from 'highlight.js/lib/core';
import python from 'highlight.js/lib/languages/python';
import bash from 'highlight.js/lib/languages/bash';

hljs.registerLanguage('python', python);
hljs.registerLanguage('bash', bash);

const ROOT = path.resolve('src');
const CODE_DIR = path.resolve('code');
const CODE_FILES = ['bigram.py', 'gpt.py'];

function resolveIncludes(html, baseDir, depth = 0) {
  if (depth > 5) throw new Error('include derinliği aşıldı');
  return html.replace(/<!--#include "([^"]+)" -->/g, (_, rel) => {
    const file = path.join(baseDir, rel);
    const content = fs.readFileSync(file, 'utf-8');
    return resolveIncludes(content, path.dirname(file), depth + 1);
  });
}

function dedent(code) {
  const lines = code.replace(/^\n+/, '').replace(/\s+$/, '').split('\n');
  const indents = lines.filter((l) => l.trim()).map((l) => l.match(/^ */)[0].length);
  const min = indents.length ? Math.min(...indents) : 0;
  return lines.map((l) => l.slice(min)).join('\n');
}

function decodeEntities(s) {
  return s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
}

// Kod blokları ve matematik derleme anında işlenir: tarayıcıya hazır HTML gider.
function renderContent(html) {
  const codeBlocks = [];
  html = html.replace(
    /<pre><code class="language-(\w+)"(?: data-title="([^"]*)")?>([\s\S]*?)<\/code><\/pre>/g,
    (_, lang, title, raw) => {
      const code = dedent(raw);
      const highlighted = hljs.highlight(code, { language: lang }).value;
      const label = title || (lang === 'python' ? 'Python · PyTorch' : lang);
      codeBlocks.push(
        `<figure class="code-block"><div class="code-head"><span class="code-title">${label}</span>` +
          `<button class="copy-btn" type="button" aria-label="Kodu kopyala">Kopyala</button></div>` +
          `<pre><code class="hljs language-${lang}">${highlighted}</code></pre></figure>`
      );
      return `@@CODE${codeBlocks.length - 1}@@`;
    }
  );

  const render = (tex, displayMode) =>
    katex.renderToString(decodeEntities(tex.trim()), {
      displayMode,
      throwOnError: true,
      strict: false,
      output: 'html',
    });

  html = html.replace(/\\\[([\s\S]+?)\\\]/g, (_, tex) => `<div class="math-display">${render(tex, true)}</div>`);
  html = html.replace(/\\\(([\s\S]+?)\\\)/g, (_, tex) => render(tex, false));
  html = html.replace(/@@CODE(\d+)@@/g, (_, i) => codeBlocks[Number(i)]);
  return html;
}

function tutorialPlugin() {
  return {
    name: 'gpt-tutorial-content',
    transformIndexHtml: {
      order: 'pre',
      handler(html) {
        return renderContent(resolveIncludes(html, ROOT));
      },
    },
    handleHotUpdate({ file, server }) {
      if (file.endsWith('.html') && file.startsWith(ROOT)) {
        server.ws.send({ type: 'full-reload' });
        return [];
      }
    },
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const m = req.url && req.url.match(/\/code\/([\w.]+\.py)$/);
        if (m && CODE_FILES.includes(m[1])) {
          res.setHeader('Content-Type', 'text/x-python; charset=utf-8');
          res.end(fs.readFileSync(path.join(CODE_DIR, m[1]), 'utf-8'));
          return;
        }
        next();
      });
    },
    generateBundle() {
      for (const name of CODE_FILES) {
        this.emitFile({
          type: 'asset',
          fileName: `code/${name}`,
          source: fs.readFileSync(path.join(CODE_DIR, name), 'utf-8'),
        });
      }
    },
  };
}

export default defineConfig({
  root: ROOT,
  base: '/gpt-tutorial/',
  publicDir: path.resolve('public'),
  plugins: [tutorialPlugin()],
  build: {
    outDir: path.resolve('dist'),
    emptyOutDir: true,
    chunkSizeWarningLimit: 1200,
  },
  server: { port: 5173 },
  preview: { port: 4173 },
});
