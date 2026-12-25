// The API against snarkjs 0.8.1, on both curves and both ways: the same bytes from every step
// that has no randomness, the same return values, and each other's files and proofs verified.
// Runs with SNARKJS set to an installed snarkjs package:
//
//   SNARKJS=/path/to/node_modules/snarkjs node --test

import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { createRequire } from 'node:module'
import { BEACON, CURVES, INPUT, recorder, scratch, SYM } from './fixtures.mjs'

const require = createRequire(import.meta.url)
const ours = require('../index.js')

const dir = process.env.SNARKJS
const skip = dir ? false : 'SNARKJS is not set'
const theirs = dir && require(path.resolve(dir))
const logger = { debug() {}, info() {}, warn() {}, error() {} }

const { at } = scratch()
const read = (file) => fs.readFileSync(file)

test('it is the snarkjs this package says it follows', { skip }, () => {
  assert.equal(JSON.parse(read(path.join(dir, 'package.json'))).version, '0.8.1')
  for (const space of ['powersOfTau', 'zKey', 'groth16', 'r1cs', 'wtns', 'curves']) {
    for (const f of Object.keys(theirs[space])) {
      assert.equal(typeof ours[space][f], 'function', `${space}.${f}`)
    }
  }
})

for (const { curve, name, r1cs, wasm } of CURVES) {
  test(`${curve}: the steps without randomness write snarkjs' bytes and return its values`, { skip }, async () => {
    const theirCurve = await theirs.curves.getCurveFromName(name)
    const ourCurve = await ours.curves.getCurveFromName(name)
    for (const k of ['name', 'q', 'r']) assert.equal(ourCurve[k], theirCurve[k])
    fs.writeFileSync(at('tiny.sym'), SYM)

    // Contributions with randomness are made once, by one side and then the other, and both
    // sides go on from the same file.
    const one = at(`${curve}-one.ptau`)
    await ours.powersOfTau.newAccumulator(theirCurve, 4, at(`${curve}-0.ptau`))
    await ours.powersOfTau.contribute(at(`${curve}-0.ptau`), one, 'ours', 'x')
    const response = at(`${curve}-response`)
    await ours.powersOfTau.exportChallenge(one, at(`${curve}-challenge`))
    await theirs.powersOfTau.challengeContribute(theirCurve, at(`${curve}-challenge`), response, 'x')

    const steps = (s, c, f) => ({
      newAccumulator: () => s.powersOfTau.newAccumulator(c, 4, f('new.ptau'), logger),
      exportChallenge: () => s.powersOfTau.exportChallenge(one, f('challenge'), logger),
      importResponse: () =>
        s.powersOfTau.importResponse(one, response, f('two.ptau'), 'theirs', true, logger),
      importBare: () =>
        s.powersOfTau.importResponse(one, response, f('bare.ptau'), 'theirs', false, logger),
      beacon: () => s.powersOfTau.beacon(f('two.ptau'), f('3.ptau'), 'end', BEACON, 10, logger),
      preparePhase2: () => s.powersOfTau.preparePhase2(f('3.ptau'), f('pot.ptau'), logger),
      convert: () => s.powersOfTau.convert(f('pot.ptau'), f('converted.ptau'), logger),
      truncate: () => s.powersOfTau.truncate(f('pot.ptau'), f('cut_'), logger),
      verifyPtau: () => s.powersOfTau.verify(f('pot.ptau'), logger),
      verifyNew: () => s.powersOfTau.verify(f('new.ptau'), logger),
      exportPtau: () => s.powersOfTau.exportJson(f('pot.ptau')),
      newZKey: () => s.zKey.newZKey(r1cs, f('pot.ptau'), f('0.zkey'), logger),
      zkeyBeacon: () => s.zKey.beacon(f('0.zkey'), f('1.zkey'), 'end', BEACON, 10, logger),
      exportBellman: () => s.zKey.exportBellman(f('1.zkey'), f('params'), logger),
      exportZkey: () => s.zKey.exportJson(f('1.zkey')),
      exportVerificationKey: () => s.zKey.exportVerificationKey(f('1.zkey'), logger),
      verifyFromInit: () => s.zKey.verifyFromInit(f('0.zkey'), f('pot.ptau'), f('1.zkey'), logger),
      verifyFromR1cs: () => s.zKey.verifyFromR1cs(r1cs, f('pot.ptau'), f('1.zkey'), logger),
      exportR1cs: () => s.r1cs.exportJson(r1cs, logger),
      calculate: () => s.wtns.calculate(INPUT, wasm, f('c.wtns')),
      debug: () => s.wtns.debug(INPUT, wasm, f('d.wtns'), at('tiny.sym'), {}, logger),
      check: () => s.wtns.check(r1cs, f('c.wtns'), logger),
      exportWtns: () => s.wtns.exportJson(f('c.wtns')),
    })
    const mine = steps(ours, ourCurve, (file) => at(`${curve}-ours-${file}`))
    const their = steps(theirs, theirCurve, (file) => at(`${curve}-theirs-${file}`))
    for (const step of Object.keys(mine)) {
      const [a, b] = [await mine[step](), await their[step]()]
      assert.deepStrictEqual(a, b, step)
    }
    const files = fs.readdirSync(path.dirname(at('x'))).filter((f) => f.startsWith(`${curve}-theirs-`))
    assert.ok(files.length > 10)
    for (const file of files) {
      const same = read(at(file)).equals(read(at(file.replace('theirs', 'ours'))))
      assert.ok(same, `${file} differs`)
    }

    const [a, b] = [await ours.r1cs.info(r1cs), await theirs.r1cs.info(r1cs)]
    for (const k of Object.keys(a)) {
      assert.deepEqual(k === 'curve' ? a.curve.name : a[k], k === 'curve' ? b.curve.name : b[k], k)
    }

    // snarkjs prints what its r1cs reader parsed.
    const { readR1cs } = createRequire(path.resolve(dir, 'package.json'))('r1csfile')
    const parsed = await readR1cs(r1cs, { loadConstraints: true, loadMap: false })
    const names = SYM.trim().split('\n').map((line) => line.split(',')[3])
    const [mineLog, theirLog] = [recorder(), recorder()]
    await ours.r1cs.print(r1cs, at('tiny.sym'), mineLog)
    theirs.r1cs.print(parsed, { varIdx2Name: ['one', ...names] }, theirLog)
    assert.deepEqual(mineLog.lines, theirLog.lines)
  })

  test(`${curve}: contributions and proofs of each verify with the other`, { skip }, async () => {
    const c = await theirs.curves.getCurveFromName(name)
    const f = (file) => at(`${curve}-mix-${file}`)
    // Each step from the other's file.
    await theirs.powersOfTau.newAccumulator(c, 4, f('0.ptau'))
    const hash = await ours.powersOfTau.contribute(f('0.ptau'), f('1.ptau'), 'ours', 'x')
    await theirs.powersOfTau.contribute(f('1.ptau'), f('2.ptau'), 'theirs', 'y')
    await ours.powersOfTau.exportChallenge(f('2.ptau'), f('challenge'))
    await ours.powersOfTau.challengeContribute(c, f('challenge'), f('response'), 'z')
    await theirs.powersOfTau.importResponse(f('2.ptau'), f('response'), f('3.ptau'), 'ours', true)
    await theirs.powersOfTau.preparePhase2(f('3.ptau'), f('pot.ptau'))
    for (const s of [ours, theirs]) assert.equal(await s.powersOfTau.verify(f('pot.ptau')), true)
    const json = await theirs.powersOfTau.exportJson(f('pot.ptau'))
    assert.equal(json.contributions[0].responseHash, Buffer.from(hash).toString('hex'))

    await ours.zKey.newZKey(r1cs, f('pot.ptau'), f('0.zkey'))
    await theirs.zKey.contribute(f('0.zkey'), f('1.zkey'), 'theirs', 'x')
    await ours.zKey.contribute(f('1.zkey'), f('2.zkey'), 'ours', 'y')
    await theirs.zKey.exportBellman(f('2.zkey'), f('params'))
    await ours.zKey.bellmanContribute(c, f('params'), f('params2'), 'z')
    await theirs.zKey.bellmanContribute(c, f('params2'), f('params3'), 'z')
    assert.equal(await ours.zKey.importBellman(f('2.zkey'), f('params3'), f('3.zkey'), 'n'), true)
    assert.equal(await theirs.zKey.importBellman(f('2.zkey'), f('params3'), f('3t.zkey'), 'n'), true)
    assert.ok(read(f('3.zkey')).equals(read(f('3t.zkey'))))
    // Parameters of another chain. In memory for snarkjs, which leaves its files open.
    assert.equal(await ours.zKey.importBellman(f('3.zkey'), f('params'), f('no.zkey'), 'n'), false)
    const args = [read(f('3.zkey')), read(f('params')), { type: 'mem' }, 'n']
    assert.equal(await theirs.zKey.importBellman(...args), false)
    for (const s of [ours, theirs]) {
      assert.equal(await s.zKey.verifyFromR1cs(r1cs, f('pot.ptau'), f('3.zkey'), logger), true)
      assert.equal(await s.zKey.verifyFromInit(f('0.zkey'), f('pot.ptau'), f('3.zkey'), logger), true)
    }

    const zkey = f('3.zkey')
    const vkey = await theirs.zKey.exportVerificationKey(zkey)
    for (const s of [ours, theirs]) {
      const { proof, publicSignals } = await s.groth16.fullProve(INPUT, wasm, zkey)
      assert.deepEqual(Object.keys(proof), ['pi_a', 'pi_b', 'pi_c', 'protocol', 'curve'])
      const calls = []
      for (const v of [ours, theirs]) {
        assert.equal(await v.groth16.verify(vkey, publicSignals, proof), true)
        const tampered = [...publicSignals.slice(0, 2), '6']
        assert.equal(await v.groth16.verify(vkey, tampered, proof), false)
        const off = { ...proof, pi_c: ['1', '1', '1'] }
        assert.equal(await v.groth16.verify(vkey, publicSignals, off), false)
        calls.push(await v.groth16.exportSolidityCallData(proof, publicSignals))
      }
      assert.equal(calls[0], calls[1])
    }
  })
}

// snarkjs' curves keep worker threads until they are ended.
test.after(async () => {
  if (!theirs) return
  for (const { name } of CURVES) await (await theirs.curves.getCurveFromName(name)).terminate()
})
