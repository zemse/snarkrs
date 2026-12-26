// What the browser tests share: a packed `@snarkrs/web` unpacked into a throwaway static site (an
// import map, no bundler) on loopback HTTP, a secure context, and a page of it in Chrome with a
// profile of its own, driven over CDP the way web/scripts/browser-parity.mjs does.

import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { mkdtempSync, mkdirSync, readFileSync, writeFileSync, rmSync, renameSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join, resolve, normalize } from 'node:path';

export const OPTIONS = {
  tarball: { type: 'string' },
  headed: { type: 'boolean', default: false },
  chrome: { type: 'string', default: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' }
};

const types = {
  '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm',
  '.json': 'application/json', '.html': 'text/html'
};

async function waitFor(f, label, ms = 30000) {
  const end = Date.now() + ms;
  for (;;) {
    const v = await f().catch(() => false);
    if (v) return v;
    if (Date.now() > end) throw new Error(`timed out: ${label}`);
    await new Promise((r) => setTimeout(r, 200));
  }
}

function cdp(url) {
  const ws = new WebSocket(url);
  let next = 0;
  const pending = new Map();
  ws.addEventListener('message', ({ data }) => {
    const m = JSON.parse(data);
    const p = pending.get(m.id);
    if (!p) return;
    pending.delete(m.id);
    if (m.error) p.reject(new Error(JSON.stringify(m.error)));
    else p.resolve(m.result);
  });
  const open = new Promise((r, j) => { ws.addEventListener('open', r); ws.addEventListener('error', j); });
  return {
    async send(method, params = {}) {
      await open;
      const id = ++next;
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        ws.send(JSON.stringify({ id, method, params }));
      });
    },
    close: () => ws.close()
  };
}

/// `use({ evaluate, site })` with `script`, a module that sets `window.ready`, running in the
/// page. `route(path)` names the file, or gives the bytes, behind a path the site does not have.
export async function inPage({ tarball, headed, chrome: binary }, script, route, use) {
  assert.ok(tarball, '--tarball is the output of npm pack');
  const site = mkdtempSync(join(tmpdir(), 'snarkrs-web-test-'));
  mkdirSync(join(site, 'node_modules/@snarkrs'), { recursive: true });
  execFileSync('tar', ['-xzf', resolve(tarball), '-C', site]);
  renameSync(join(site, 'package'), join(site, 'node_modules/@snarkrs/web'));
  const { exports } = JSON.parse(readFileSync(join(site, 'node_modules/@snarkrs/web/package.json'), 'utf8'));
  const imports = Object.fromEntries(
    Object.entries(exports).map(([name, to]) => [
      `@snarkrs/web${name.slice(1)}`,
      `/node_modules/@snarkrs/web/${(to.default ?? to).slice(2)}`
    ])
  );
  writeFileSync(
    join(site, 'index.html'),
    `<!doctype html><meta charset="utf-8">
<script type="importmap">${JSON.stringify({ imports })}</script>
<script type="module">${script}</script>`
  );

  const server = createServer((req, res) => {
    const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    const routed = route(path);
    const file = routed ?? join(site, normalize(path === '/' ? '/index.html' : path));
    if (!routed && !file.startsWith(site)) return res.writeHead(403).end();
    try {
      const body = typeof file === 'string' ? readFileSync(file) : file;
      const type = types[extname(typeof file === 'string' ? file : path)];
      res.writeHead(200, { 'Content-Type': type ?? 'application/octet-stream', 'Cache-Control': 'no-store' });
      res.end(body);
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const origin = `http://127.0.0.1:${server.address().port}`;

  const profile = join(site, 'chrome-profile');
  const chrome = spawn(binary, [
    '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run',
    '--no-default-browser-check', '--enable-unsafe-webgpu',
    ...(headed ? [] : ['--headless=new']), 'about:blank'
  ], { stdio: 'ignore' });

  try {
    const port = await waitFor(
      async () => Number(readFileSync(join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]),
      'Chrome debugger port'
    );
    const tab = await (await fetch(`http://127.0.0.1:${port}/json/new?${origin}/`, { method: 'PUT' })).json();
    const tabWs = cdp(tab.webSocketDebuggerUrl);
    const evaluate = async (expression) => {
      const r = await tabWs.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
      if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? JSON.stringify(r.exceptionDetails));
      return r.result.value;
    };
    await waitFor(() => evaluate('window.ready === true'), 'page ready');
    const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    console.log(`${version.Browser}${headed ? '' : ' (headless)'}`);
    const used = await use({ evaluate, site });
    tabWs.close();
    return used;
  } finally {
    chrome.kill();
    server.close();
    rmSync(site, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  }
}
