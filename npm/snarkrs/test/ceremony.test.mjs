// A whole ceremony through the API, on both curves and on every backend this machine has: ptau
// to proof, by every path in and out of the two files. test/snarkjs.test.mjs holds the same
// files against snarkjs.

import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { BEACON, CURVES, hasMetal, INPUT, recorder, scratch } from './fixtures.mjs'

const require = createRequire(import.meta.url)
const { curves, fileInfo, groth16, powersOfTau, wtns, zKey } = require('../index.js')

const { at } = scratch()
const read = (file) => fs.readFileSync(file)
const isHash = (h) => assert.ok(h.constructor === Uint8Array && h.length === 64)

const BACKENDS = (await hasMetal(at)) ? ['cpu', 'metal'] : ['cpu']

for (const { curve, name, r1cs, wasm } of CURVES) {
  for (const backend of BACKENDS) {
    test(`${curve} on ${backend}: from a new ptau to a verified proof`, async () => {
      const f = (file) => at(`${curve}-${backend}-${file}`)
      const o = { backend }

      // Phase 1: our own entropy, a response made from a challenge, a beacon.
      const first = await powersOfTau.newAccumulator(name, 4, f('0.ptau'))
      isHash(first)
      isHash(await powersOfTau.contribute(f('0.ptau'), f('1.ptau'), 'one', 'some text', null, o))
      isHash(await powersOfTau.exportChallenge(f('1.ptau'), f('challenge')))
      const named = await curves.getCurveFromName(name)
      assert.equal(
        await powersOfTau.challengeContribute(named, f('challenge'), f('response'), 'x', null, o),
        undefined,
      )
      const imported = await powersOfTau.importResponse(
        f('1.ptau'), f('response'), f('2.ptau'), 'two', true,
      )
      isHash(imported)
      isHash(await powersOfTau.beacon(f('2.ptau'), f('3.ptau'), 'end', BEACON, 10, null, o))
      assert.equal(
        await powersOfTau.preparePhase2(pathToFileURL(f('3.ptau')), f('pot.ptau'), null, o),
        undefined,
      )
      const log = recorder()
      assert.equal(await powersOfTau.verify(f('pot.ptau'), log), true)
      assert.ok(log.has('info', /Powers of Tau Ok/))

      const info = await fileInfo(f('pot.ptau'))
      assert.equal(info.type, 'ptau')
      assert.equal(info.curve, name)
      assert.equal(info.power, 4)
      assert.ok(info.prepared && info.complete && !info.truncated)
      assert.deepEqual(info.contributions, [
        { type: 'contribution', name: 'one' },
        { type: 'contribution', name: 'two' },
        { type: 'beacon', name: 'end' },
      ])

      const json = await powersOfTau.exportJson(f('pot.ptau'))
      assert.equal(json.contributions.length, 3)
      assert.equal(json.tauG1.length, 31)
      assert.deepEqual(await powersOfTau.exportJson(read(f('pot.ptau'))), json)

      // Phase 2: our own entropy, a bellman response, a beacon.
      isHash(await zKey.newZKey(r1cs, f('pot.ptau'), f('0.zkey'), null, o))
      isHash(await zKey.contribute(f('0.zkey'), f('1.zkey'), 'one', 'some text', null, o))
      assert.equal(await zKey.exportBellman(f('1.zkey'), f('params')), undefined)
      isHash(await zKey.bellmanContribute(name, f('params'), f('params2'), 'y', null, o))
      assert.equal(await zKey.importBellman(f('1.zkey'), f('params2'), f('2.zkey'), 'two'), true)
      isHash(await zKey.beacon(f('2.zkey'), f('final.zkey'), 'end', BEACON, 10, null, o))
      const files = [f('pot.ptau'), f('final.zkey')]
      assert.equal(await zKey.verifyFromInit(f('0.zkey'), ...files), true)
      for (const check of ['exact', 'random']) {
        assert.equal(await zKey.verifyFromR1cs(r1cs, ...files, null, { ...o, check }), true)
      }
      assert.equal((await zKey.exportJson(f('final.zkey'))).protocol, 'groth16')
      const key = await fileInfo(f('final.zkey'))
      assert.equal(key.nPublic, 3)
      assert.deepEqual(key.contributions.map((c) => c.name), ['one', 'two', 'end'])

      // The proof.
      const vkey = await zKey.exportVerificationKey(f('final.zkey'))
      assert.equal(vkey.curve, name)
      const options = { ...o, vkey, stageTimings: true }
      const made = await groth16.fullProve(INPUT, wasm, f('final.zkey'), null, null, options)
      assert.equal(made.backend, backend)
      assert.ok(made.timings.totalUs > 0)
      assert.equal(made.fallbacks, undefined)
      assert.deepEqual(made.publicSignals, ['105', '3', '5'])
      assert.equal(await groth16.verify(vkey, made.publicSignals, made.proof), true)
      const call = await groth16.exportSolidityCallData(made.proof, made.publicSignals)
      assert.match(call, /^\["?0x/)
      assert.match(await zKey.exportSolidityVerifier(f('final.zkey')), /function verifyProof/)

      // With the .wtns, as snarkjs takes it and with the options in the logger's place.
      const mem = { type: 'mem' }
      await wtns.calculate(INPUT, wasm, mem)
      for (const args of [[null, o], [o]]) {
        const { proof, publicSignals } = await groth16.prove(f('final.zkey'), mem, ...args)
        assert.equal(await groth16.verify(vkey, publicSignals, proof), true)
      }
    })
  }

  test(`${curve}: every backend writes the same files`, { skip: BACKENDS.length < 2 }, async () => {
    const files = await Promise.all(
      BACKENDS.map(async (backend) => {
        const f = (file) => at(`${curve}-same-${backend}-${file}`)
        const o = { backend }
        await powersOfTau.newAccumulator(name, 4, f('0.ptau'))
        await powersOfTau.beacon(f('0.ptau'), f('1.ptau'), 'b', BEACON, 10, null, o)
        await powersOfTau.preparePhase2(f('1.ptau'), f('pot.ptau'), null, o)
        await powersOfTau.convert(f('pot.ptau'), f('converted.ptau'), null, o)
        await zKey.newZKey(r1cs, f('pot.ptau'), f('0.zkey'), null, o)
        await zKey.beacon(f('0.zkey'), f('1.zkey'), 'b', BEACON, 10, null, o)
        return ['pot.ptau', 'converted.ptau', '0.zkey', '1.zkey'].map((n) => read(f(n)))
      }),
    )
    for (const other of files.slice(1)) assert.deepEqual(other, files[0])
  })

  test(`${curve}: a tampered file does not verify`, async () => {
    const f = (file) => at(`${curve}-bad-${file}`)
    await powersOfTau.newAccumulator(name, 4, f('0.ptau'))
    await powersOfTau.contribute(f('0.ptau'), f('1.ptau'))
    await powersOfTau.preparePhase2(f('1.ptau'), f('pot.ptau'))
    await zKey.newZKey(r1cs, f('pot.ptau'), f('0.zkey'))
    await zKey.contribute(f('0.zkey'), f('1.zkey'))

    // Two points of a section change places: each is still a point of the curve.
    const swapped = async (from, to, id) => {
      const { sections } = await fileInfo(from)
      const { offset } = sections.find((s) => s.id === id)
      const point = name === 'bn128' ? 64 : 96
      const bytes = read(from)
      const [a, b] = [1, 2].map((i) => Buffer.from(bytes.subarray(offset + i * point, offset + (i + 1) * point)))
      assert.notDeepEqual(a, b)
      b.copy(bytes, offset + point)
      a.copy(bytes, offset + 2 * point)
      fs.writeFileSync(to, bytes)
    }
    for (const id of [2, 14]) {
      await swapped(f('pot.ptau'), f('bad.ptau'), id)
      const log = recorder()
      assert.equal(await powersOfTau.verify(f('bad.ptau'), log), false, `ptau section ${id}`)
      assert.ok(log.lines.some(([level]) => level === 'error'))
    }
    for (const id of [5, 9]) {
      await swapped(f('1.zkey'), f('bad.zkey'), id)
      const log = recorder()
      const files = [f('pot.ptau'), f('bad.zkey'), log]
      assert.equal(await zKey.verifyFromR1cs(r1cs, ...files), false, `zkey section ${id}`)
      assert.equal(await zKey.verifyFromInit(f('0.zkey'), ...files), false, `zkey section ${id}`)
      assert.ok(log.lines.some(([level]) => level === 'error'))
    }
    // A point that is on no curve.
    const bytes = read(f('pot.ptau'))
    const { sections } = await fileInfo(f('pot.ptau'))
    bytes[sections.find((s) => s.id === 4).offset] ^= 1
    fs.writeFileSync(f('bad.ptau'), bytes)
    assert.equal(await powersOfTau.verify(f('bad.ptau')), false)
  })
}

test('a contribution builds on the state asked for', async () => {
  const f = (file) => at(`state-${file}`)
  const hex = (h) => Buffer.from(h).toString('hex')
  const is = (state, contributions, lastName, hash) => {
    assert.equal(state.contributions, contributions)
    assert.equal(state.lastName, lastName)
    assert.equal(hex(state.hash), hex(hash))
  }
  const first = await powersOfTau.newAccumulator('bn128', 4, f('0.ptau'))
  is(await powersOfTau.contributionState(f('0.ptau')), 0, undefined, first)
  const on = (expect) => ({ expect, backend: 'cpu' })
  await powersOfTau.contribute(f('0.ptau'), f('1.ptau'), 'Zo\u00eb', 'x', null, on(first))
  const one = await powersOfTau.contributionState(read(f('1.ptau')))
  is(one, 1, 'Zo\u00eb', one.hash)
  const again = (expect) => powersOfTau.contribute(f('1.ptau'), f('2.ptau'), 'b', 'x', null, on(expect))
  await assert.rejects(again(first), /not the one expected/)
  await assert.rejects(again('12ab'), /64 bytes in hex/)
  await assert.rejects(again(12), TypeError)
  assert.ok(!fs.existsSync(f('2.ptau')))
  // Pasted as it is printed.
  await again(hex(one.hash).toUpperCase().replace(/.{8}/g, '$& \n'))

  await powersOfTau.exportChallenge(f('1.ptau'), f('challenge'))
  assert.equal(hex(await powersOfTau.challengeHash(f('challenge'))), hex(one.hash))
  const answer = (expect) =>
    powersOfTau.challengeContribute('bn128', f('challenge'), f('response'), 'x', null, on(expect))
  await assert.rejects(answer(first), /not the one expected/)
  await answer(one.hash)

  await powersOfTau.preparePhase2(f('1.ptau'), f('pot.ptau'))
  const circuit = await zKey.newZKey(CURVES[0].r1cs, f('pot.ptau'), f('0.zkey'))
  is(await zKey.contributionState(f('0.zkey')), 0, undefined, circuit)
  const hash = await zKey.contribute(f('0.zkey'), f('1.zkey'), 'one', 'x', null, on(circuit))
  is(await zKey.contributionState(f('1.zkey')), 1, 'one', hash)
  await zKey.exportBellman(f('1.zkey'), f('params'))
  is(await zKey.bellmanContributionState('bn128', f('params')), 1, undefined, hash)
  await assert.rejects(
    zKey.bellmanContribute('bn128', f('params'), f('params2'), 'x', null, on(circuit)),
    /not the one expected/,
  )
})

test('secretMemory is one of three', async () => {
  const f = (file) => at(`memory-${file}`)
  await powersOfTau.newAccumulator('bn128', 3, f('0.ptau'))
  const run = (secretMemory) =>
    powersOfTau.contribute(f('0.ptau'), f('1.ptau'), 'n', 'x', null, { secretMemory, backend: 'cpu' })
  for (const policy of ['best-effort', 'locked-or-no-swap']) isHash(await run(policy))
  await assert.rejects(run('maybe'), /unknown secretMemory/)
})

test('a key nobody contributed to is refused, warned about or allowed, as asked', async () => {
  const f = (file) => at(`unblinded-${file}`)
  const { name, r1cs } = CURVES[0]
  await powersOfTau.newAccumulator(name, 4, f('0.ptau'))
  await powersOfTau.beacon(f('0.ptau'), f('1.ptau'), '', BEACON, 10)
  const log = recorder()
  assert.equal(await powersOfTau.verify(f('1.ptau'), log), true)
  assert.ok(log.has('warn', /beacon/))
  assert.equal(await powersOfTau.verify(f('1.ptau'), log, { strict: true }), false)
  assert.equal(await powersOfTau.verify(f('1.ptau'), null, { maxBeaconExp: 9 }), false)

  await powersOfTau.preparePhase2(f('1.ptau'), f('pot.ptau'))
  await zKey.newZKey(r1cs, f('pot.ptau'), f('0.zkey'))
  for (const refused of [zKey.exportVerificationKey, (z) => zKey.exportSolidityVerifier(z)]) {
    await assert.rejects(refused(f('0.zkey')), /gamma_g2 equals delta_g2/)
  }
  const allowed = recorder()
  await zKey.exportVerificationKey(f('0.zkey'), allowed, { allowUnblinded: true })
  assert.ok(allowed.has('warn', /records no phase-2 contribution/))

  await zKey.beacon(f('0.zkey'), f('1.zkey'), '', BEACON, 10)
  const beacon = recorder()
  await zKey.exportSolidityVerifier(f('1.zkey'), {}, beacon)
  assert.ok(beacon.has('warn', /is a beacon/))
  await assert.rejects(zKey.exportVerificationKey(f('1.zkey'), null, { strict: true }), /beacon/)
})

test('truncate writes the powers asked for, and an import without points has none', async () => {
  const f = (file) => at(`cut-${file}`)
  await powersOfTau.newAccumulator('bn128', 4, f('0.ptau'))
  await powersOfTau.contribute(f('0.ptau'), f('1.ptau'), 'n')
  await powersOfTau.preparePhase2(f('1.ptau'), f('pot.ptau'))
  assert.equal(await powersOfTau.truncate(f('pot.ptau'), f('a_'), null, { powers: [2] }), true)
  assert.ok(fs.existsSync(f('a_02.ptau')) && !fs.existsSync(f('a_01.ptau')))
  assert.equal(await powersOfTau.truncate(f('pot.ptau'), f('b_')), true)
  assert.deepEqual(read(f('b_02.ptau')), read(f('a_02.ptau')))
  assert.equal((await fileInfo(f('b_03.ptau'))).ceremonyPower, 4)
  await assert.rejects(powersOfTau.contribute(f('b_03.ptau'), f('x.ptau'), 'n'), /truncated/)

  await powersOfTau.exportChallenge(f('1.ptau'), f('challenge'))
  await powersOfTau.challengeContribute('bn254', f('challenge'), f('response'))
  await powersOfTau.importResponse(f('1.ptau'), f('response'), f('bare.ptau'), 'm')
  const bare = await fileInfo(f('bare.ptau'))
  assert.deepEqual(bare.sections.map((s) => s.id), [1, 7])
})

test('a step held to a memory limit writes the same file', async () => {
  const f = (file) => at(`spill-${file}`)
  await powersOfTau.newAccumulator('bn128', 12, f('0.ptau'))
  await powersOfTau.beacon(f('0.ptau'), f('1.ptau'), '', BEACON, 10, null, { backend: 'cpu' })
  const log = recorder()
  fs.mkdirSync(f('dir'))
  const small = { backend: 'cpu', memoryLimit: 1, spillDir: f('dir') }
  await powersOfTau.preparePhase2(f('1.ptau'), f('small.ptau'), log, small)
  assert.ok(log.has('info', /scratch file/))
  await powersOfTau.preparePhase2(f('1.ptau'), f('off.ptau'), null, { memoryLimit: 'off' })
  assert.ok(read(f('small.ptau')).equals(read(f('off.ptau'))))
  assert.deepEqual(fs.readdirSync(f('dir')), [])
})
