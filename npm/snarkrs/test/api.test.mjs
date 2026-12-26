// What every call promises: work off the JS thread, progress and log lines to the caller and
// none on the console, and errors as rejections.

import test from 'node:test'
import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import { CURVES, hasMetal, INPUT, INPUT_FILE, recorder, scratch, SYM } from './fixtures.mjs'

const require = createRequire(import.meta.url)
const { Prover, curves, fileInfo, groth16, powersOfTau, r1cs, wtns, verify, zKey } = require('../index.js')

const { at } = scratch()
const [BN, BLS] = CURVES
const METAL = await hasMetal(at)

await powersOfTau.newAccumulator('bn128', 11, at('big.ptau'))

test('the event loop turns while a call runs, and its progress arrives', async () => {
  await powersOfTau.newAccumulator('bn128', 13, at('long.ptau'))
  let ticks = 0
  let longest = 0
  let last = performance.now()
  const timer = setInterval(() => {
    const now = performance.now()
    longest = Math.max(longest, now - last)
    last = now
    ticks += 1
  }, 5)
  const seen = []
  const start = performance.now()
  await powersOfTau.preparePhase2(at('long.ptau'), at('prepared.ptau'), null, {
    backend: 'cpu',
    onProgress: (p) => seen.push(p),
  })
  const took = performance.now() - start
  clearInterval(timer)
  // The step is some hundred milliseconds; a blocked loop would have ticked once at the end.
  assert.ok(took > 50, `the step took ${took} ms, too short to say anything`)
  assert.ok(ticks >= took / 50, `${ticks} ticks in ${took} ms`)
  assert.ok(longest < took / 2, `the loop stood still for ${longest} of ${took} ms`)
  assert.ok(seen.length > 0)
  for (const { phase, done, total } of seen) {
    assert.equal(typeof phase, 'string')
    assert.ok(done >= 0 && (total === undefined || done <= total))
  }
  // Throttled: the phases themselves, and ten a second.
  const phases = new Set(seen.map((p) => p.phase)).size
  assert.ok(seen.length <= phases + took / 100 + 1, `${seen.length} reports in ${took} ms`)
})

test('ceremony steps leave the file system its threads', async () => {
  const steps = Array.from({ length: 6 }, (_, i) =>
    powersOfTau.preparePhase2(at('big.ptau'), at(`many-${i}.ptau`), null, { backend: 'cpu' }),
  )
  let done = false
  const all = Promise.all(steps).then(() => (done = true))
  for (let i = 0; i < 20; i++) await fs.promises.stat(at('big.ptau'))
  assert.equal(done, false)
  await all
})

test('a callback that throws or rejects changes nothing', async () => {
  const bad = () => { throw new Error('from the callback') }
  const rejecting = async () => { throw new Error('from the callback') }
  for (const f of [bad, rejecting]) {
    const logger = { debug: f, info: f, warn: f, error: f }
    const hash = await powersOfTau.contribute(at('big.ptau'), at('c.ptau'), 'n', 'e', logger, {
      onProgress: f,
    })
    assert.equal(hash.length, 64)
  }
})

test('nothing is printed, and entropy is in no line and no error', () => {
  const script = `
    const { groth16, powersOfTau, r1cs, wtns, zKey } = require(process.argv[1])
    const [dir, r1csFile, wasm] = process.argv.slice(2)
    const lines = []
    const log = (m) => lines.push(m)
    const logger = { debug: log, info: log, warn: log, error: log }
    const at = (f) => dir + '/quiet-' + f
    const SECRET = 'correct horse battery'
    ;(async () => {
      await powersOfTau.newAccumulator('bn128', 4, at('0.ptau'))
      await powersOfTau.contribute(at('0.ptau'), at('1.ptau'), 'n', SECRET, logger)
      await powersOfTau.preparePhase2(at('1.ptau'), at('pot.ptau'), null, { memoryLimit: 1 })
      await powersOfTau.verify(at('1.ptau'))
      await powersOfTau.verify(at('0.ptau'))
      await zKey.newZKey(r1csFile, at('pot.ptau'), at('0.zkey'))
      await zKey.contribute(at('0.zkey'), at('1.zkey'), undefined, SECRET, logger)
      await zKey.exportVerificationKey(at('0.zkey'), null, { allowUnblinded: true })
      await zKey.verifyFromR1cs(r1csFile, at('pot.ptau'), at('1.zkey'))
      await r1cs.info(r1csFile)
      const made = await groth16.fullProve({ a: 1, b: 2, c: 3 }, wasm, at('1.zkey'))
      await powersOfTau.contribute(at('none'), at('x'), 'n', SECRET, logger).catch((e) => log(e.stack))
      await zKey.contribute(at('none'), at('x'), 'n', { SECRET }, logger).catch((e) => log(e.stack))
      if (!lines.length || lines.some((l) => l.includes(SECRET))) process.exitCode = 3
    })()`
  const index = fileURLToPath(new URL('../index.js', import.meta.url))
  // A closed stdin, which a prompt would read.
  const args = ['-e', script, index, at(''), BN.r1cs, BN.wasm]
  const run = spawnSync(process.execPath, args, { encoding: 'utf8', input: '' })
  assert.deepEqual([run.status, run.stdout, run.stderr], [0, '', ''])
})

test('a file that is not there, or not its kind, is an Error that names it', async () => {
  const none = at('none')
  const ptau = at('big.ptau')
  for (const call of [
    () => powersOfTau.verify(none),
    () => powersOfTau.contribute(none, at('x')),
    () => powersOfTau.preparePhase2(none, at('x')),
    () => powersOfTau.exportJson(none),
    () => zKey.newZKey(none, ptau, at('x')),
    () => zKey.verifyFromInit(none, none, none),
    () => zKey.exportVerificationKey(none),
    () => r1cs.info(none),
    () => fileInfo(none),
    () => Prover.load(none),
    () => groth16.prove(none, none),
  ]) {
    await assert.rejects(call(), (e) => e instanceof Error && e.message.includes(none), String(call))
  }
  await assert.rejects(powersOfTau.verify(BN.r1cs), /not a ptau file/)
  await assert.rejects(zKey.verifyFromInit(ptau, ptau, ptau), /not a zkey file/)
  await assert.rejects(zKey.newZKey(BN.r1cs, ptau, at('x')), /not prepared/)
  assert.ok(!fs.existsSync(at('x')))
  await assert.rejects(powersOfTau.contribute(ptau, at('no/such/dir')), Error)
})

test('what is no file, or cannot be one in memory, is a TypeError', async () => {
  const ptau = at('big.ptau')
  const mem = { type: 'mem' }
  for (const call of [
    () => powersOfTau.verify(7),
    () => powersOfTau.verify(undefined),
    () => powersOfTau.verify({ type: 'bigMem' }),
    () => powersOfTau.verify(mem),
    () => powersOfTau.contribute(ptau, new Uint8Array(8)),
    () => powersOfTau.contribute(ptau, { type: 'bigMem' }),
    () => powersOfTau.contribute(ptau, undefined),
    () => powersOfTau.exportJson(ptau, false, { out: mem }),
    () => zKey.exportJson(BN.zkey, 'out.json'),
  ]) {
    await assert.rejects(call(), TypeError, String(call))
  }
  const refused = { name: 'TypeError', message: /truncate writes a file for each power/ }
  await assert.rejects(powersOfTau.truncate(ptau, mem), refused)
  assert.deepEqual(mem, { type: 'mem' })
})

test('arguments that make no sense are refused before any work', async () => {
  const ptau = at('big.ptau')
  await assert.rejects(powersOfTau.newAccumulator('bn128', 29, at('x')), /between 1 and 28/)
  await assert.rejects(powersOfTau.newAccumulator('secp256k1', 4, at('x')), /Curve not supported/)
  await assert.rejects(powersOfTau.newAccumulator({}, 4, at('x')), TypeError)
  for (const [hash, exp] of [['0x12', 10], ['123', 10], ['', 10], ['0102', 9], ['0102', 64]]) {
    await assert.rejects(powersOfTau.beacon(ptau, at('x'), 'n', hash, exp), /beacon|Iterations/)
  }
  await assert.rejects(powersOfTau.contribute(ptau, at('x'), 'n', 12345), (e) => {
    return e instanceof TypeError && !e.message.includes('12345')
  })
  const options = { backend: 'cpu' }
  await assert.rejects(powersOfTau.contribute(ptau, at('x'), 'n', 'e', options), /logger must have/)
  const bad = (o) => powersOfTau.verify(ptau, null, o)
  await assert.rejects(bad({ maxBeaconExp: 64 }), /at most 63/)
  await assert.rejects(bad({ memoryLimit: -1 }), TypeError)
  await assert.rejects(bad({ onProgress: true }), TypeError)
  await assert.rejects(zKey.verifyFromInit(ptau, ptau, ptau, null, { check: 'some' }), /exact or random/)
  await assert.rejects(powersOfTau.contribute(ptau, at('x'), '', '', null, { backend: 'tpu' }), /unknown backend/)
})

test('a contribution runs on no backend without a constant-time key scale', async () => {
  // wgpu has no ceremony kernels at all, and CUDA none for BN254's key: refused by name.
  for (const backend of ['wgpu', 'cuda']) {
    const refused = new RegExp(`backend \`${backend}\` is unavailable`)
    await assert.rejects(
      powersOfTau.contribute(at('big.ptau'), at('x'), 'n', 'e', null, { backend }),
      refused,
    )
  }
  assert.ok(!fs.existsSync(at('x')))
})

test('curves are told by name, q and r, and snarkjs objects by their name', async () => {
  const bn = await curves.getCurveFromName('BN-254')
  assert.equal(bn.name, 'bn128')
  assert.equal(await curves.getCurveFromQ(bn.q), bn)
  const bls = await curves.getCurveFromName('bls12-381')
  assert.equal(await curves.getCurveFromR(String(bls.r)), bls)
  assert.equal(await bls.terminate(), undefined)
  await assert.rejects(curves.getCurveFromName('p256'), /Curve not supported: p256/)
  await assert.rejects(curves.getCurveFromR(bn.q), /Curve not supported/)
  const theirs = { name: 'bls12381', G1: {}, Fr: {} }
  await powersOfTau.newAccumulator(theirs, 2, at('bls.ptau'))
  assert.equal((await fileInfo(at('bls.ptau'))).curve, 'bls12381')
})

for (const c of CURVES) {
  test(`${c.curve}: r1cs.info, print and exportJson, from a path and from bytes`, async () => {
    fs.writeFileSync(at('tiny.sym'), SYM)
    for (const circuit of [c.r1cs, fs.readFileSync(c.r1cs), { type: 'mem', data: fs.readFileSync(c.r1cs) }]) {
      const info = await r1cs.info(circuit)
      assert.equal(info.curve, await curves.getCurveFromName(c.name))
      assert.equal(info.prime, info.curve.r)
      assert.deepEqual([info.nVars, info.nConstraints, info.nOutputs], [6, 2, 1])
      const log = recorder()
      assert.equal(await r1cs.print(circuit, at('tiny.sym'), log), undefined)
      assert.equal(log.lines.length, 2)
      assert.match(log.lines[0][1], /^\[ \d+main\.a \] \* \[ main\.b \] - \[ \d+main\.t \] = 0$/)
      assert.equal((await r1cs.exportJson(circuit)).constraints.length, 2)
    }
    const info = await fileInfo(c.r1cs)
    assert.deepEqual([info.type, info.curve, info.nVars], ['r1cs', c.name, 6])
  })

  test(`${c.curve}: wtns.calculate, debug, check and exportJson`, async () => {
    const out = at(`${c.curve}.wtns`)
    assert.equal(await wtns.calculate(INPUT, c.wasm, out), undefined)
    if (process.platform !== 'win32') assert.equal(fs.statSync(out).mode & 0o777, 0o600)
    const mem = { type: 'mem' }
    await wtns.calculate(INPUT_FILE, fs.readFileSync(c.wasm), mem)
    assert.equal(mem.data.constructor, Uint8Array)
    assert.deepEqual(Buffer.from(mem.data), fs.readFileSync(out))
    fs.writeFileSync(at('tiny.sym'), SYM)
    await wtns.debug(INPUT, c.wasm, at('debug.wtns'), at('tiny.sym'), { get: true, set: true })
    assert.deepEqual(fs.readFileSync(at('debug.wtns')), fs.readFileSync(out))
    await assert.rejects(wtns.debug(INPUT, c.wasm, mem, at('no.sym'), {}), /ENOENT/)

    const want = [1n, 105n, 3n, 5n, 7n, 15n]
    assert.deepEqual(await wtns.exportJson(out), want)
    assert.deepEqual(await wtns.exportJson(mem), want)
    assert.equal((await fileInfo(out)).nWitness, 6)

    const log = recorder()
    assert.equal(await wtns.check(c.r1cs, out, log), true)
    assert.ok(log.has('info', /WITNESS IS CORRECT/))
    const bytes = fs.readFileSync(out)
    bytes[bytes.length - 32] ^= 1
    fs.writeFileSync(at('bad.wtns'), bytes)
    assert.equal(await wtns.check(c.r1cs, at('bad.wtns'), log), false)
    assert.ok(log.has('warn', /constraint 0/))
    const other = c === BN ? BLS : BN
    await assert.rejects(wtns.check(other.r1cs, out), /does not match the curve/)

    await assert.rejects(wtns.calculate({ a: 1 }, c.wasm, mem), /Not all inputs/)
    await assert.rejects(wtns.calculate({ ...INPUT, d: 1 }, c.wasm, mem), /signal d/)
    await assert.rejects(wtns.calculate(7, c.wasm, mem), TypeError)
  })

  test(`${c.curve}: a proof is as asked, and a changed one is refused`, async () => {
    const vkey = await zKey.exportVerificationKey(c.zkey, null, { allowUnblinded: true })
    const mem = { type: 'mem' }
    await wtns.calculate(INPUT, c.wasm, mem)

    // A pool of its own for each call, one after another and beside each other.
    for (const threads of [1, 3, 2]) {
      const { proof, publicSignals } = await groth16.prove(c.zkey, mem, null, { threads })
      assert.equal(await groth16.verify(vkey, publicSignals, proof), true)
    }
    const prover = await Prover.load(c.zkey, { backend: 'cpu', threads: 2, vkey })
    const many = await Promise.all([1, 2, undefined].map((threads) => prover.prove(mem, { threads })))
    for (const { proof, publicSignals } of many) assert.ok(prover.verify(vkey, publicSignals, proof))
    prover.close()

    const options = { constantWork: true, subgroupCheck: true, vkey, stageTimings: true, backend: 'cpu' }
    const made = await groth16.prove(fs.readFileSync(c.zkey), mem, null, options)
    assert.equal(made.backend, 'cpu')
    assert.ok(made.timings.msmUs > 0 && made.timings.verifyUs > 0)
    const { proof, publicSignals } = made
    const unchecked = { selfVerify: false, stageTimings: true }
    assert.equal((await groth16.prove(c.zkey, mem, null, unchecked)).timings.verifyUs, 0)

    const log = recorder()
    const swapped = { ...proof, pi_a: proof.pi_c, pi_c: proof.pi_a }
    assert.equal(await groth16.verify(vkey, publicSignals, swapped, log), false)
    assert.ok(log.has('error', /Invalid proof/))
    const off = { ...proof, pi_a: ['1', '1', '1'] }
    assert.equal(await groth16.verify(vkey, publicSignals, off, log), false)
    assert.throws(() => verify(vkey, publicSignals, off), /reading the proof/)
    assert.equal(await groth16.verify(vkey, ['1', '2'], proof), false)
    assert.equal(await groth16.verify(vkey, publicSignals.map(BigInt), proof), true)
    const padded = publicSignals.map((s) => `0${s}`)
    assert.equal(verify(vkey, padded, proof), true)
    assert.throws(() => verify(vkey, padded, proof, { strict: true }), /leading zero/)
    assert.equal(await groth16.verify(vkey, padded, proof, null, { strict: true }), false)
    const unsafe = { ...vkey, vk_delta_2: vkey.vk_gamma_2 }
    await assert.rejects(groth16.verify(unsafe, publicSignals, proof), /gamma_g2 equals delta_g2/)

    // A vkey of another circuit, by its public input count, and a witness of another.
    const fewer = { ...vkey, nPublic: 2, IC: vkey.IC.slice(1) }
    await assert.rejects(groth16.prove(c.zkey, mem, null, { vkey: fewer }), /private wires/)
    await assert.rejects(Prover.load(c.zkey, { vkey: fewer }), /private wires/)
    const wrong = Buffer.from(mem.data)
    wrong[wrong.length - 32] ^= 1
    await assert.rejects(groth16.prove(c.zkey, wrong), /witness/)
  })
}

test('a key that calls every wire public is refused without a vkey', async () => {
  // tiny_mul with its private input public, and its one inner wire: the r1cs header after n8,
  // the prime and nVars is nOutputs, nPubInputs and nPrvInputs.
  const { sections } = await fileInfo(BN.r1cs)
  const counts = sections.find((s) => s.id === 1).offset + 4 + 32 + 4
  const circuit = fs.readFileSync(BN.r1cs)
  assert.deepEqual([0, 4, 8].map((i) => circuit.readUInt32LE(counts + i)), [1, 2, 1])
  circuit.writeUInt32LE(4, counts + 4)
  circuit.writeUInt32LE(0, counts + 8)
  fs.writeFileSync(at('public.r1cs'), circuit)
  await powersOfTau.newAccumulator('bn128', 4, at('p0.ptau'))
  await powersOfTau.contribute(at('p0.ptau'), at('p1.ptau'))
  await powersOfTau.preparePhase2(at('p1.ptau'), at('p.ptau'))
  await zKey.newZKey(at('public.r1cs'), at('p.ptau'), at('p0.zkey'))
  await zKey.contribute(at('p0.zkey'), at('p.zkey'))
  const mem = { type: 'mem' }
  await wtns.calculate(INPUT, BN.wasm, mem)
  const refused = /declares all 5 witness wires public/
  await assert.rejects(groth16.prove(at('p.zkey'), mem), refused)
  await assert.rejects(groth16.fullProve(INPUT, BN.wasm, at('p.zkey')), refused)
  const prover = await Prover.load(at('p.zkey'))
  await assert.rejects(prover.prove(mem), refused)
  const vkey = await zKey.exportVerificationKey(at('p.zkey'))
  assert.equal((await prover.prove(mem, { vkey })).publicSignals.length, 5)
  prover.close()
})

test('a proof a GPU cannot verify is tried again there and then on the CPU', { skip: !METAL }, async () => {
  // A witness that satisfies nothing fails on every backend, so the whole ladder runs.
  const mem = { type: 'mem' }
  await wtns.calculate(INPUT, BN.wasm, mem)
  const wrong = Buffer.from(mem.data)
  wrong[wrong.length - 32] ^= 1
  const backend = 'metal'
  const warned = (log) => log.lines.filter(([l]) => l === 'warn').map(([, line]) => line)
  for (const zkey of [BN.zkey, fs.readFileSync(BN.zkey), BLS.zkey]) {
    const w = zkey === BLS.zkey ? { type: 'mem' } : wrong
    if (zkey === BLS.zkey) {
      await wtns.calculate(INPUT, BLS.wasm, w)
      w.data[w.data.length - 32] ^= 1
    }
    const prover = await Prover.load(zkey, { backend })
    for (const prove of [
      (log, o) => prover.prove(w, { logger: log, ...o }),
      (log, o) => groth16.prove(zkey, w, log, { backend, ...o }),
    ]) {
      const log = recorder()
      await assert.rejects(prove(log), /wrong witness, a bad key or a faulty backend/)
      const [again, cpu] = warned(log)
      assert.match(again, /proving again on metal/)
      assert.match(cpu, /proving on the cpu/)
      const alone = recorder()
      await assert.rejects(prove(alone, { fallback: false }), /wrong witness/)
      assert.deepEqual(warned(alone), [])
    }
    prover.close()
  }
})

test('the witness binary runs only when asked for', { skip: process.platform === 'win32' }, async () => {
  const binary = at('circuit')
  const copy = `#!/bin/sh\ncp "${at('native.wtns')}" "$2"\n`
  fs.writeFileSync(binary, copy, { mode: 0o755 })
  fs.writeFileSync(at('circuit.dat'), '')
  await wtns.calculate(INPUT, BN.wasm, at('native.wtns'))
  const mem = { type: 'mem' }
  await assert.rejects(wtns.calculate(INPUT_FILE, binary, at('n.wtns')), /nativeWitness/)
  const nativeWitness = true
  await wtns.calculate(INPUT_FILE, binary, at('n.wtns'), { nativeWitness })
  assert.deepEqual(fs.readFileSync(at('n.wtns')), fs.readFileSync(at('native.wtns')))
  await assert.rejects(wtns.calculate(INPUT, binary, at('n.wtns'), { nativeWitness }), /from a file/)
  await assert.rejects(wtns.calculate(INPUT_FILE, binary, mem, { nativeWitness }), /its output/)
  const limited = { nativeWitness, witnessTimeout: 5 }
  await assert.rejects(wtns.calculate(INPUT_FILE, binary, at('n.wtns'), limited), /cannot stop/)
  const { publicSignals } = await groth16.fullProve(INPUT_FILE, binary, BN.zkey, null, { nativeWitness })
  assert.deepEqual(publicSignals, ['105', '3', '5'])
})

test('a truncated file is described and not refused', async () => {
  const bytes = fs.readFileSync(at('big.ptau'))
  fs.writeFileSync(at('cut.ptau'), bytes.subarray(0, bytes.length >> 1))
  const info = await fileInfo(at('cut.ptau'))
  assert.ok(info.truncated && !info.complete)
  assert.equal(info.power, 11)
  const last = info.sections.at(-1)
  assert.ok(last.bytes < last.declared)
  assert.equal((await fileInfo(at('big.ptau'))).truncated, false)
  assert.equal((await fileInfo(BN.zkey)).nPublic, 3)
  await assert.rejects(fileInfo(INPUT_FILE), /not a ptau, zkey, r1cs or wtns file/)
})
