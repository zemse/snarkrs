// Drives the page's "Your own key" section in Chrome, on the real prover and snarkjs.
//
// Serves the page with its own Vite, picks files through CDP (no file dialog), proves on each
// curve with and without a verification key, checks the downloaded proof.json and public.json
// with the snarkjs CLI, and then walks through every refusal. Needs `npm run wasm` first.
//
//   node scripts/own-key.mjs --bn254 ../bench/artifacts/sha256 \
//     --bls12381 ../bench/artifacts-bls12381/sha256 --large ../bench/artifacts/anon-aadhaar
//
// An artifact directory holds circuit.zkey, circuit.wtns, circuit.r1cs or <name>.r1cs, and
// vkey.json. --large is a BN254 circuit past the 128 MiB binding, refused under
// `?profile=floor`. --shot saves a screenshot of the finished section. SNARKJS overrides the
// snarkjs binary.
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import {
  copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, truncateSync, writeFileSync
} from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { sveltekit } from '@sveltejs/kit/vite';
import { createServer } from 'vite';

const { values } = parseArgs({
  options: {
    bn254: { type: 'string' },
    bls12381: { type: 'string' },
    large: { type: 'string' },
    shot: { type: 'string' },
    headed: { type: 'boolean', default: false },
    chrome: { type: 'string', default: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' }
  }
});
assert.ok(values.bn254 && values.bls12381, 'give --bn254 and --bls12381 artifact directories');
const web = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const snarkjs =
  process.env.SNARKJS ?? join(homedir(), '.npm/_npx/ee57ba8622dd4899/node_modules/.bin/snarkjs');
const art = (dir) => ({
  zkey: resolve(dir, 'circuit.zkey'), wtns: resolve(dir, 'circuit.wtns'), vkey: resolve(dir, 'vkey.json'),
  r1cs: resolve(dir, readdirSync(dir).find((f) => f.endsWith('.r1cs')))
});
const bn = art(values.bn254);
const bls = art(values.bls12381);

const scratch = mkdtempSync(join(tmpdir(), 'snarkrs-own-key-'));
const downloads = join(scratch, 'downloads');
mkdirSync(downloads);

/// A copy of a file with `edit(bytes, DataView)` applied.
function edited(name, from, edit) {
  const bytes = readFileSync(from);
  const out = edit(bytes, new DataView(bytes.buffer, bytes.byteOffset, bytes.length)) ?? bytes;
  writeFileSync(join(scratch, name), out);
  return join(scratch, name);
}
const sectionAt = (dv, id) => {
  for (let at = 12; ; at += 12 + Number(dv.getBigUint64(at + 4, true))) {
    if (dv.getUint32(at, true) === id) return at + 12;
  }
};
const protocol = (id) => (_, dv) => dv.setUint32(sectionAt(dv, 1), id, true);
const files = {
  plonk: edited('plonk.zkey', bn.zkey, protocol(2)),
  fflonk: edited('fflonk.zkey', bn.zkey, protocol(10)),
  short: edited('short.zkey', bn.zkey, (b) => b.subarray(0, b.length / 2)),
  empty: edited('empty.zkey', bn.zkey, (b) => b.subarray(0, 0)),
  otherField: edited('other.zkey', bn.zkey, (b, dv) => void (b[sectionAt(dv, 2) + 40] ^= 2)),
  oneMore: edited('longer.wtns', bn.wtns, (_, dv) => {
    const at = sectionAt(dv, 1) + 36;
    dv.setUint32(at, dv.getUint32(at, true) + 1, true);
  }),
  wrongBn: edited('wrong-bn254.wtns', bn.wtns, (b, dv) => void (b[sectionAt(dv, 2) + 32 * 2000] ^= 1)),
  wrongBls: edited('wrong-bls12381.wtns', bls.wtns, (b, dv) => void (b[sectionAt(dv, 2) + 32 * 2000] ^= 1)),
  notJson: edited('not.json', bn.wtns, (b) => b.subarray(0, 64)),
  otherVkey: join(scratch, 'other-vkey.json'),
  huge: join(scratch, 'huge.zkey')
};
const vkey = JSON.parse(readFileSync(bn.vkey, 'utf8'));
writeFileSync(files.otherVkey, JSON.stringify({ ...vkey, vk_delta_2: vkey.vk_gamma_2 }));
// Sparse, so it costs no disk.
copyFileSync(bn.zkey, files.huge);
truncateSync(files.huge, 2.5 * 1024 ** 3);

const requests = [];
const server = await createServer({
  root: web, configFile: false, logLevel: 'error',
  server: { host: '127.0.0.1', port: 0, open: false },
  plugins: [sveltekit(), {
    name: 'request-log',
    configureServer(vite) {
      vite.middlewares.use((req, _res, next) => { requests.push(`${req.method} ${req.url}`); next(); });
    }
  }]
});
await server.listen();
const origin = `http://127.0.0.1:${server.httpServer.address().port}`;

const profile = join(scratch, 'chrome-profile');
const chrome = spawn(values.chrome, [
  '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run', '--window-size=1100,1400',
  '--no-default-browser-check', ...(values.headed ? [] : ['--headless=new']), 'about:blank'
], { stdio: 'ignore' });

async function waitFor(f, label, ms = 120000) {
  const end = Date.now() + ms;
  for (;;) {
    const v = await f();
    if (v) return v;
    if (Date.now() > end) throw new Error(`timed out: ${label}`);
    await new Promise((r) => setTimeout(r, 100));
  }
}

function cdp(url) {
  const ws = new WebSocket(url);
  let next = 0;
  const pending = new Map();
  const seen = [];
  ws.addEventListener('message', ({ data }) => {
    const m = JSON.parse(data);
    if (m.method) seen.push(m);
    const p = pending.get(m.id);
    if (!p) return;
    pending.delete(m.id);
    m.error ? p.reject(new Error(JSON.stringify(m.error))) : p.resolve(m.result);
  });
  const open = new Promise((r, j) => { ws.addEventListener('open', r); ws.addEventListener('error', j); });
  return {
    seen,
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

let page;
try {
  const portFile = join(profile, 'DevToolsActivePort');
  await waitFor(() => existsSync(portFile) && readFileSync(portFile, 'utf8').includes('\n'), 'Chrome debugger port');
  const port = readFileSync(portFile, 'utf8').split('\n')[0];
  const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
  console.log(`${version.Browser}${values.headed ? '' : ' (headless)'}`);
  const tab = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
  page = cdp(tab.webSocketDebuggerUrl);
  for (const domain of ['Page', 'Runtime', 'DOM', 'Network']) await page.send(`${domain}.enable`);
  const browser = cdp(version.webSocketDebuggerUrl);
  await browser.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: downloads });

  const evaluate = async (expression) => {
    const r = await page.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
    return r.result.value;
  };
  const open = async (query) => {
    await page.send('Page.navigate', { url: `${origin}/${query}` });
    await waitFor(() => evaluate(`document.querySelector('.go .word')?.textContent === 'GO'`), 'the page');
  };
  /// Sets the three inputs and waits until the page has judged them.
  const pick = async (...paths) => {
    const { root } = await page.send('DOM.getDocument');
    const { nodeIds } = await page.send('DOM.querySelectorAll', { nodeId: root.nodeId, selector: '.files input' });
    for (const [i, path] of paths.entries()) {
      if (path) await page.send('DOM.setFileInputFiles', { nodeId: nodeIds[i], files: [path] });
      else await evaluate(`(() => { const el = document.querySelectorAll('.files input')[${i}];
        el.value = ''; el.dispatchEvent(new Event('change', { bubbles: true })); })()`);
    }
    await new Promise((r) => setTimeout(r, 300));
  };
  const state = () => evaluate(`(() => {
    const own = document.querySelector('.own');
    return {
      error: own.querySelector(':scope > .bad')?.textContent ?? null,
      canProve: !own.querySelector('.prove').disabled,
      about: [...own.querySelectorAll(':scope > .fine')].at(-1)?.textContent.replace(/\\s+/g, ' ').trim(),
      cells: [...own.querySelectorAll('td')].map((td) => td.innerText.replace(/\\s+/g, ' ').trim()),
      status: own.querySelector('tbody tr')?.className.split(' ')[0] ?? null,
      links: own.querySelectorAll('a[download]').length,
      dial: document.querySelector('.go').innerText,
      catalogue: [...document.querySelectorAll('main > .results tbody tr')].map((tr) => tr.className.split(' ')[0])
    };
  })()`);
  const prove = async () => {
    await evaluate(`document.querySelector('.prove').click()`);
    await waitFor(() => evaluate(`!!document.querySelector('.files input:disabled')`), 'the run to start');
    await waitFor(() => evaluate(`!document.querySelector('.files input:disabled')`), 'the run to end', 600000);
    return state();
  };

  await open('?reps=2&warmup=1');
  const idle = (await state()).catalogue;
  for (const [curve, a] of [['BN254', bn], ['BLS12-381', bls]]) {
    const info = execFileSync(snarkjs, ['r1cs', 'info', a.r1cs], { encoding: 'utf8' });
    const constraints = Number(info.match(/# of Constraints: (\d+)/)[1]).toLocaleString('en-US');
    for (const [label, vk] of [['own vkey', a.vkey], ['no vkey', null]]) {
      await pick(a.zkey, a.wtns, vk);
      const before = await state();
      assert.equal(before.error, null);
      assert.ok(before.canProve);
      assert.ok(before.about.startsWith(`${curve}, ${constraints} constraints`), before.about);
      const s = await prove();
      assert.equal(s.error, null);
      assert.equal(s.status, 'done', JSON.stringify(s));
      assert.match(s.cells[5], /(faster|slower) both verified/);
      assert.deepEqual(s.catalogue, idle, 'the catalogue rows are untouched');
      assert.equal(s.dial, 'GO');
      for (const f of ['proof.json', 'public.json']) {
        rmSync(join(downloads, f), { force: true });
        await evaluate(`document.querySelector('.own a[download="${f}"]').click()`);
        await waitFor(() => existsSync(join(downloads, f)), `${f} to download`, 10000);
      }
      const out = execFileSync(snarkjs, ['groth16', 'verify', a.vkey, join(downloads, 'public.json'), join(downloads, 'proof.json')], { encoding: 'utf8' });
      assert.match(out, /OK!/);
      console.log(`${curve}, ${label}: ${s.cells.slice(1).join(' | ')}; downloads verified by snarkjs`);
      if (values.shot && curve === 'BLS12-381' && !vk) {
        const box = await evaluate(`(() => { const r = document.querySelector('.own').getBoundingClientRect();
          return { x: 0, y: r.top + scrollY - 24, width: innerWidth, height: r.height + 48, scale: 1 }; })()`);
        const shot = await page.send('Page.captureScreenshot', { format: 'png', clip: box, captureBeyondViewport: true });
        writeFileSync(values.shot, Buffer.from(shot.data, 'base64'));
      }
    }
  }
  await evaluate(`document.querySelector('.work-mode input').click()`);
  await pick(bn.zkey, bn.wtns, null);
  assert.match((await prove()).cells[3], /constant-work/);
  await evaluate(`document.querySelector('.work-mode input').click()`);
  console.log('constant-work applies to the own key too');

  // Refused as they are picked, with nothing to press.
  const refused = [
    [[bn.r1cs, bn.wtns], /is not a proving key \(\.zkey\): it is a constraint system \(\.r1cs\)/],
    [[bn.wtns, null], /is not a proving key \(\.zkey\): it is a witness/],
    [[bn.vkey, null], /is not a proving key \(\.zkey\): it does not start with "zkey"/],
    [[files.empty, null], /it does not start with "zkey"/],
    [[files.short, null], /is cut short/],
    [[files.plonk, null], /is a PLONK key, and this prover does Groth16 only/],
    [[files.fflonk, null], /is an FFLONK key/],
    [[files.otherField, null], /on a curve other than/],
    [[bn.zkey, bn.zkey], /is not a witness \(\.wtns\): it is a proving key/],
    [[bn.zkey, bls.wtns], /it is over BLS12-381 and the key is on BN254/],
    [[bls.zkey, bn.wtns], /it is over BN254 and the key is on BLS12-381/],
    [[bn.zkey, files.oneMore], /does not match the key: it has [\d,]+ values and the key's circuit has [\d,]+ wires/],
    [[bn.zkey, bn.wtns, files.notJson], /is not JSON/],
    [[bn.zkey, bn.wtns, bls.vkey], /is not this key's: it is for bls12381/],
    [[files.huge, bn.wtns, null], /is 2\.50 GB, and a browser prover can hold a key of up to 2 GB/]
  ];
  for (const [paths, error] of refused) {
    await pick(paths[0], paths[1], paths[2] ?? null);
    const s = await state();
    assert.match(s.error ?? 'nothing refused', error);
    assert.equal(s.canProve, false);
    console.log(`refused: ${s.error}`);
  }
  // Refused by proving: what the headers cannot say.
  for (const [paths, error] of [
    [[bn.zkey, files.wrongBn, null], /the witness does not match the key: it does not satisfy the circuit/],
    [[bls.zkey, files.wrongBls, null], /the witness does not match the key: it does not satisfy the circuit/],
    [[bn.zkey, bn.wtns, files.otherVkey], /that verification key is not the one inside this proving key/]
  ]) {
    await pick(...paths);
    assert.equal((await state()).error, null);
    const s = await prove();
    assert.match(s.error ?? 'nothing refused', error);
    assert.equal(s.links, 0);
    console.log(`refused after a run: ${s.error}`);
  }
  await pick(bn.zkey, bn.wtns, null);
  assert.equal((await prove()).status, 'done', 'a refusal leaves the next run working');

  if (values.large) {
    const large = art(values.large);
    await open('?profile=floor&reps=1&warmup=1');
    await pick(large.zkey, large.wtns, null);
    const s = (await state()).canProve ? await prove() : await state();
    assert.match(s.error ?? 'nothing refused', /too large for this device: it needs [\d.]+ MiB in one GPU buffer/);
    console.log(`refused under the floor profile: ${s.error}`);
  }

  // Nothing but page loads: no body goes anywhere, on this origin or another.
  assert.ok(requests.length && requests.every((r) => r.startsWith('GET ')), requests.join('\n'));
  const sent = page.seen.filter((m) => m.method === 'Network.requestWillBeSent').map((m) => m.params.request);
  for (const r of sent) {
    assert.ok(/^(data|blob):/.test(r.url) || r.url.startsWith(origin), `a request left the page: ${r.url}`);
    assert.ok(!r.hasPostData, r.url);
  }
  const thrown = page.seen.filter((m) => m.method === 'Runtime.exceptionThrown');
  assert.equal(thrown.length, 0, JSON.stringify(thrown));
  console.log(`\nown key: all passed, ${requests.length} requests, every one a GET for the page itself`);
} catch (e) {
  console.error(e);
  process.exitCode = 1;
} finally {
  page?.close();
  chrome.kill();
  await new Promise((r) => (chrome.exitCode !== null || chrome.signalCode !== null ? r() : chrome.once('exit', r)));
  await server.close();
  rmSync(scratch, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
process.exit();
