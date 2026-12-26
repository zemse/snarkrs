// Files in memory: a whole ceremony on each curve without a path, the bytes and the return
// values those of paths, snarkjs' and ours taking each other's, and what a failure leaves.

import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { createRequire } from 'node:module'
import { BEACON, CURVES, INPUT, INPUT_FILE, recorder, scratch, SYM } from './fixtures.mjs'

const require = createRequire(import.meta.url)
const ours = require('../index.js')
const native = require('../binding.js')
const { powersOfTau, zKey, r1cs, wtns, groth16, fileInfo } = ours

const theirs = process.env.SNARKJS && require(path.resolve(process.env.SNARKJS))
const { dir, at } = scratch()
const read = (file) => fs.readFileSync(file)
const mem = () => ({ type: 'mem' })
const cpu = { backend: 'cpu' }

/** The steps without randomness from `start` on, each file where `f` puts it. */
async function rest(s, curve, circuit, start, f, options) {
  const out = {}
  const last = [null, options]
  out.prepare = await s.powersOfTau.preparePhase2(start, f('pot.ptau'), ...last)
  out.convert = await s.powersOfTau.convert(f('pot.ptau'), f('converted.ptau'), ...last)
  out.init = await s.zKey.newZKey(circuit, f('pot.ptau'), f('0.zkey'), ...last)
  out.key = await s.zKey.beacon(f('0.zkey'), f('1.zkey'), 'end', BEACON, 10, ...last)
  out.bellman = await s.zKey.exportBellman(f('1.zkey'), f('params'))
  out.fromInit = await s.zKey.verifyFromInit(f('0.zkey'), f('pot.ptau'), f('1.zkey'))
  out.fromR1cs = await s.zKey.verifyFromR1cs(circuit, f('pot.ptau'), f('1.zkey'))
  out.vkey = await s.zKey.exportVerificationKey(f('1.zkey'))
  out.json = await s.zKey.exportJson(f('1.zkey'))
  out.ptauJson = await s.powersOfTau.exportJson(f('pot.ptau'))
  return out
}

/** One object a name, as a path is one string. */
function files() {
  const all = {}
  return Object.assign((name) => (all[name] ??= mem()), { all })
}

for (const { curve, name, r1cs: circuitPath, wasm, zkey } of CURVES) {
  const circuit = new Uint8Array(read(circuitPath))

  test(`${curve}: a ceremony in memory is the one on paths`, async () => {
    const before = fs.readdirSync(dir).length
    const [p0, p1, p2, p3] = [mem(), mem(), mem(), mem()]
    const first = await powersOfTau.newAccumulator(name, 4, p0)
    assert.ok(first instanceof Uint8Array && first.length === 64)
    assert.ok(p0.data instanceof Uint8Array)
    const [challenge, response] = [mem(), mem()]
    assert.ok((await powersOfTau.contribute(p0, p1, 'a', 'x')) instanceof Uint8Array)
    await powersOfTau.exportChallenge(p1, challenge)
    assert.equal(await powersOfTau.challengeContribute(name, challenge, response, 'y'), undefined)
    await powersOfTau.importResponse(p1, response, p2, 'b', true)
    await powersOfTau.beacon(p2, p3, 'end', BEACON, 10, null, cpu)
    assert.equal(await powersOfTau.verify(p3), true)
    const f = files()
    const inMemory = await rest(ours, name, circuit, p3, f, cpu)
    assert.equal(fs.readdirSync(dir).length, before, 'something was written to disk')
    assert.ok(inMemory.fromInit && inMemory.fromR1cs)

    // The same from paths, and from a file each way.
    const g = (file) => at(`${curve}-path-${file}`)
    fs.writeFileSync(g('start.ptau'), p3.data)
    const onDisk = await rest(ours, name, circuitPath, g('start.ptau'), g, cpu)
    assert.deepStrictEqual(inMemory, onDisk)
    for (const [file, { data }] of Object.entries(f.all)) {
      assert.ok(read(g(file)).equals(data), `${file} differs`)
    }
    const mixed = mem()
    await zKey.newZKey(circuitPath, f('pot.ptau').data, mixed)
    assert.ok(Buffer.from(mixed.data).equals(f('0.zkey').data))
    await zKey.contribute(mixed, g('2.zkey'), 'c', 'z')
    await zKey.contribute(g('2.zkey'), mixed, 'd', 'z')
    assert.equal(await zKey.verifyFromInit(f('0.zkey'), g('pot.ptau'), mixed), true)
    fs.writeFileSync(g('3.zkey'), mixed.data)
    assert.equal(await zKey.verifyFromR1cs(circuit, f('pot.ptau'), g('3.zkey')), true)

    // Bellman's, and an import that does not follow.
    const [params, imported, no] = [mem(), mem(), mem()]
    assert.ok((await zKey.bellmanContribute(name, f('params'), params, 'q')) instanceof Uint8Array)
    assert.equal(await zKey.importBellman(f('1.zkey'), params, imported, 'n'), true)
    assert.equal(await zKey.verifyFromInit(f('0.zkey'), f('pot.ptau'), imported), true)
    assert.equal(await zKey.importBellman(imported, f('params'), no, 'n'), false)
    assert.deepEqual(no, mem())

    // What only reads.
    const info = await fileInfo(f('1.zkey'))
    assert.deepEqual(info, await fileInfo(g('1.zkey')))
    assert.equal(info.contributions.length, 1)
    assert.deepEqual(await fileInfo(circuit), await fileInfo(circuitPath))
    const log = recorder()
    const contract = await zKey.exportSolidityVerifier(f('1.zkey'), {}, log)
    assert.equal(contract, await zKey.exportSolidityVerifier(g('1.zkey')))
    assert.ok(log.has('warn', /the zkey given is a beacon/), JSON.stringify(log.lines))
    const cut = at(`${curve}-cut_`)
    assert.equal(await powersOfTau.truncate(f('pot.ptau'), cut, null, { powers: [3] }), true)
    assert.equal((await fileInfo(`${cut}03.ptau`)).power, 3)

    // A witness and a proof with it.
    const w = mem()
    await wtns.debug(INPUT, new Uint8Array(read(wasm)), w, Buffer.from(SYM), {})
    assert.equal(await wtns.check(circuit, w), true)
    assert.equal(await wtns.check(circuitPath, w.data), true)
    const { proof, publicSignals } = await groth16.prove(f('1.zkey'), w)
    assert.equal(await groth16.verify(inMemory.vkey, publicSignals, proof), true)
  })

  test(`${curve}: a call that fails leaves the file in memory alone`, async () => {
    const good = new Uint8Array(read(zkey))
    const old = new Uint8Array([1, 2, 3])
    for (const bad of [
      good.slice(0, good.length - 1),
      good.slice(0, 40),
      new Uint8Array(0),
      good.map((b, i) => (i >= 8 && i < 12 ? 0xff : b)),
    ]) {
      const out = { type: 'mem', data: old }
      await assert.rejects(zKey.contribute(bad, out, 'n', 'e'), Error)
      await assert.rejects(zKey.exportBellman({ type: 'mem', data: bad }, out), /the bytes given/)
      await assert.rejects(zKey.exportJson(bad), Error)
      assert.equal(out.data, old)
      assert.deepEqual([...old], [1, 2, 3])
    }
    const tampered = good.slice()
    tampered[tampered.length - 200] ^= 1
    const [ptau, pot, init] = [mem(), mem(), mem()]
    await powersOfTau.newAccumulator(name, 4, ptau)
    await powersOfTau.beacon(ptau, ptau, 'n', BEACON, 10)
    await powersOfTau.preparePhase2(ptau, pot)
    await zKey.newZKey(circuit, pot, init)
    assert.equal(await zKey.verifyFromInit(init, pot, tampered), false)
    pot.data[pot.data.length >> 1] ^= 1
    assert.equal(await powersOfTau.verify(pot), false)
  })

  test(`${curve}: bytes changed after a call has started do not change it`, async () => {
    const bytes = new Uint8Array(read(zkey))
    const [a, b] = [mem(), mem()]
    const run = zKey.beacon(bytes, a, 'n', BEACON, 10, null, cpu)
    bytes.fill(0)
    await run
    await zKey.beacon(zkey, b, 'n', BEACON, 10, null, cpu)
    assert.ok(Buffer.from(a.data).equals(b.data))
  })

  test(`${curve}: exportJson to a file`, async () => {
    const f = (file) => at(`${curve}-json-${file}`)
    const [ptau, w] = [mem(), f('w.wtns')]
    await powersOfTau.newAccumulator(name, 2, ptau)
    await wtns.calculate(INPUT_FILE, wasm, w)
    const numbers = (key) => JSON.parse(JSON.stringify(key))
    for (const [file, write, value] of [
      ['ptau', (o) => powersOfTau.exportJson(ptau, false, o), await powersOfTau.exportJson(ptau)],
      ['ptau2', (o) => powersOfTau.exportJson(ptau, o), await powersOfTau.exportJson(ptau)],
      ['zkey', (o) => zKey.exportJson(zkey, o), numbers(await zKey.exportJson(zkey))],
      ['r1cs', (o) => r1cs.exportJson(circuit, null, o), await r1cs.exportJson(circuit)],
      ['wtns', (o) => wtns.exportJson(w, o), (await wtns.exportJson(w)).map(String)],
    ]) {
      assert.equal(await write({ out: f(file) }), undefined)
      assert.deepEqual(JSON.parse(read(f(file))), value, file)
      if (process.platform !== 'win32') {
        const mode = fs.statSync(f(file)).mode & 0o777
        assert.equal(mode, file === 'wtns' ? 0o600 : 0o666 & ~process.umask(), file)
      }
    }
    fs.writeFileSync(f('zkey'), 'old')
    await assert.rejects(zKey.exportJson(new Uint8Array(9), { out: f('zkey') }), Error)
    assert.equal(read(f('zkey')).toString(), 'old')
    assert.deepEqual(fs.readdirSync(dir).filter((x) => x.includes('stage')), [])

    // Past the longest string there is, which here is 1000 bytes.
    const long = native.zkeyExportJson(zkey, { limit: 1000 })
    await assert.rejects(long, /longer than the 1000 bytes .* option `out`/)
  })

  test(`${curve}: snarkjs and this package take each other's files in memory`, { skip: !theirs }, async () => {
    const c = await theirs.curves.getCurveFromName(name)
    const logger = { debug() {}, info() {}, warn() {}, error() {} }
    // Each step from the other's, both ways round.
    for (const [a, b] of [[ours, theirs], [theirs, ours]]) {
      const f = files()
      await a.powersOfTau.newAccumulator(c, 4, f('0'))
      await b.powersOfTau.contribute(f('0'), f('1'), 'b', 'x')
      await a.powersOfTau.contribute(f('1'), f('2'), 'a', 'y')
      await b.powersOfTau.exportChallenge(f('2'), f('challenge'))
      await a.powersOfTau.challengeContribute(c, f('challenge'), f('response'), 'z')
      await b.powersOfTau.importResponse(f('2'), f('response'), f('3'), 'a', true)
      await a.powersOfTau.beacon(f('3'), f('4'), 'end', BEACON, 10)
      await b.powersOfTau.preparePhase2(f('4'), f('pot'))
      await a.zKey.newZKey(circuit, f('pot'), f('z0'))
      await b.zKey.contribute(f('z0'), f('z1'), 'b', 'x')
      await a.zKey.exportBellman(f('z1'), f('params'))
      await b.zKey.bellmanContribute(c, f('params'), f('params2'), 'q')
      assert.equal(await a.zKey.importBellman(f('z1'), f('params2'), f('z2'), 'n'), true)
      await b.zKey.beacon(f('z2'), f('z3'), 'end', BEACON, 10)
      for (const s of [a, b]) {
        assert.equal(await s.powersOfTau.verify(f('pot'), logger), true)
        assert.equal(await s.zKey.verifyFromInit(f('z0'), f('pot'), f('z3'), logger), true)
        assert.equal(await s.zKey.verifyFromR1cs(circuit, f('pot'), f('z3'), logger), true)
      }

      // The steps without randomness: the same values and the same bytes.
      const [g, h] = [files(), files()]
      const [mine, their] = [await rest(a, c, circuit, f('4'), g), await rest(b, c, circuit, f('4'), h)]
      assert.deepStrictEqual(mine, their)
      for (const [file, { data }] of Object.entries(g.all)) {
        assert.ok(Buffer.from(data).equals(h(file).data), `${file} differs`)
      }
    }
  })
}

test('a memory limit holds in memory only with a directory for the scratch', async () => {
  const [start, whole] = [mem(), mem()]
  await powersOfTau.newAccumulator('bn128', 12, start)
  await powersOfTau.beacon(start, start, '', BEACON, 10, null, cpu)
  await powersOfTau.preparePhase2(start, whole, null, { ...cpu, memoryLimit: 'off' })
  const spillDir = at('spill')
  fs.mkdirSync(spillDir)
  for (const options of [{}, { spillDir }]) {
    const [out, log] = [mem(), recorder()]
    await powersOfTau.preparePhase2(start, out, log, { ...cpu, memoryLimit: 1, ...options })
    assert.equal(log.has('info', /scratch file/), Boolean(options.spillDir))
    assert.ok(Buffer.from(out.data).equals(whole.data))
    assert.deepEqual(fs.readdirSync(spillDir), [])
  }
})

// snarkjs' curves keep worker threads until they are ended.
test.after(async () => {
  if (!theirs) return
  for (const { name } of CURVES) await (await theirs.curves.getCurveFromName(name)).terminate()
})
