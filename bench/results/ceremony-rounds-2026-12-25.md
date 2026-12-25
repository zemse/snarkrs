# One participant's round of a large ceremony, powers 19 to 22, on the M2 Max and a T4, 2026-12-25

What a participant pays at each power: phase 1 `powersoftau contribute` on an unprepared ptau
and `powersoftau verify` of the result, phase 2 `zkey contribute` on a key whose domain is
exactly 2^power and `zkey verify` (r1cs form, the exact check, snarkjs' default) of the
result. BN254 and BLS12-381; snarkrs on the CPU and on the machine's GPU, and snarkjs 0.8.1.
Seconds, wall clock of the command: the median of 3 runs under 60 s, 1 run above that.

Binary: snarkrs built at `767ccf21` (`cargo build --release -p snarkrs --features metal` on
the Mac, `cargo zigbuild --release -p snarkrs --features cuda --target
x86_64-unknown-linux-gnu.2.31` for the T4). `db0d422a`, main during the cross build, changes
only `release-plz.toml`. Runner: `bench/scripts/ceremony-rounds.py`, which writes every run
with the load averages read just before it.

**The snarkjs cells marked TODO were not measured.** The run was cut short so the Mac could go
back to other sessions: snarkjs has BN254 powers 19 on the Mac and 19 and 20 on the T4, and no
BLS12-381 cell on either machine. snarkjs is the slow column (a T4 phase 1 contribution is
463 s at power 19 and 924 s at 20, doubling with each power), so the remaining cells are
roughly 11 h of T4 time and 3 h of Mac time.

## apple-m2-max

**Apple M2 Max (8 performance and 4 efficiency cores, 96 GiB, 38-core GPU, macOS 27.3), snarkrs
`767ccf21`, 2026-12-25 16:14 to 17:07 IST. The Mac was shared and loaded: the one-minute load
average before a run was 15.8 to 59.1, median 28.5** (another session's zig and Rust builds and
circuit runs beside ours). Under that load the CPU columns are upper bounds on a quiet Mac;
Metal's numbers move less. snarkjs ran on node 25.9.0.

<table>
<thead>
<tr><th rowspan="2">power</th><th rowspan="2">phase</th><th rowspan="2">command</th><th colspan="3">BN254</th><th colspan="3">BLS12-381</th></tr>
<tr><th align="right">snarkrs cpu (s)</th><th align="right">snarkrs metal (s)</th><th align="right">snarkjs 0.8.1 (s)</th><th align="right">snarkrs cpu (s)</th><th align="right">snarkrs metal (s)</th><th align="right">snarkjs 0.8.1 (s)</th></tr>
</thead>
<tbody>
<tr><td rowspan="4">19</td><td rowspan="2">1</td><td><code>powersoftau contribute</code></td><td align="right">11.2</td><td align="right">3.6</td><td align="right">142.4</td><td align="right">21.1</td><td align="right">6.7</td><td align="right">TODO</td></tr>
<tr><td><code>powersoftau verify</code></td><td align="right">2.3</td><td align="right">n/a</td><td align="right">2.1</td><td align="right">3.0</td><td align="right">n/a</td><td align="right">TODO</td></tr>
<tr><td rowspan="2">2</td><td><code>zkey contribute</code></td><td align="right">3.6</td><td align="right">0.76</td><td align="right">24.8</td><td align="right">6.0</td><td align="right">1.9</td><td align="right">TODO</td></tr>
<tr><td><code>zkey verify</code></td><td align="right">0.89</td><td align="right">0.94</td><td align="right">36.0</td><td align="right">1.8</td><td align="right">1.8</td><td align="right">TODO</td></tr>
<tr><td rowspan="4">20</td><td rowspan="2">1</td><td><code>powersoftau contribute</code></td><td align="right">30.1</td><td align="right">9.0</td><td align="right">TODO</td><td align="right">38.2</td><td align="right">13.5</td><td align="right">TODO</td></tr>
<tr><td><code>powersoftau verify</code></td><td align="right">5.8</td><td align="right">n/a</td><td align="right">TODO</td><td align="right">5.9</td><td align="right">n/a</td><td align="right">TODO</td></tr>
<tr><td rowspan="2">2</td><td><code>zkey contribute</code></td><td align="right">8.0</td><td align="right">1.8</td><td align="right">TODO</td><td align="right">11.6</td><td align="right">3.7</td><td align="right">TODO</td></tr>
<tr><td><code>zkey verify</code></td><td align="right">3.3</td><td align="right">3.0</td><td align="right">TODO</td><td align="right">3.3</td><td align="right">3.3</td><td align="right">TODO</td></tr>
<tr><td rowspan="4">21</td><td rowspan="2">1</td><td><code>powersoftau contribute</code></td><td align="right">47.2</td><td align="right">12.9</td><td align="right">TODO</td><td align="right">76.7</td><td align="right">26.7</td><td align="right">TODO</td></tr>
<tr><td><code>powersoftau verify</code></td><td align="right">4.9</td><td align="right">n/a</td><td align="right">TODO</td><td align="right">23.6</td><td align="right">n/a</td><td align="right">TODO</td></tr>
<tr><td rowspan="2">2</td><td><code>zkey contribute</code></td><td align="right">12.7</td><td align="right">2.9</td><td align="right">TODO</td><td align="right">35.1</td><td align="right">10.0</td><td align="right">TODO</td></tr>
<tr><td><code>zkey verify</code></td><td align="right">3.7</td><td align="right">3.7</td><td align="right">TODO</td><td align="right">7.8</td><td align="right">7.4</td><td align="right">TODO</td></tr>
<tr><td rowspan="4">22</td><td rowspan="2">1</td><td><code>powersoftau contribute</code></td><td align="right">83.0</td><td align="right">28.0</td><td align="right">TODO</td><td align="right">204.3</td><td align="right">55.7</td><td align="right">TODO</td></tr>
<tr><td><code>powersoftau verify</code></td><td align="right">11.0</td><td align="right">n/a</td><td align="right">TODO</td><td align="right">23.7</td><td align="right">n/a</td><td align="right">TODO</td></tr>
<tr><td rowspan="2">2</td><td><code>zkey contribute</code></td><td align="right">34.4</td><td align="right">6.1</td><td align="right">TODO</td><td align="right">45.9</td><td align="right">14.9</td><td align="right">TODO</td></tr>
<tr><td><code>zkey verify</code></td><td align="right">7.1</td><td align="right">7.1</td><td align="right">TODO</td><td align="right">13.0</td><td align="right">13.4</td><td align="right">TODO</td></tr>
</tbody>
</table>

## g4dn.2xlarge

**g4dn.2xlarge (Xeon Platinum 8259CL, 8 vCPUs, 32 GiB, Tesla T4 driver 595.112.13, Deep
Learning Base OSS Nvidia Driver GPU AMI, Ubuntu 22.04), snarkrs `767ccf21`, 2026-12-25 10:25
to 11:52 UTC. Nothing else ran on the boxes; the load average of 2 to 8 is our own threads.**
BN254 is instance `i-03b1ffac8c681dd1b`, BLS12-381 `i-02dba5d966ce7f6a4`: two rentals of the
same type, so a BN254 against BLS12-381 comparison crosses boxes. A third box
(`i-03b0fc2d658d81aec`) repeated BLS12-381 at power 22 and agreed with the second within 1% on
every cell (below). Inputs on the instance store, snarkjs on node 22.12.0, and the first CUDA
command (NVRTC and driver JIT) paid in an untimed warmup at power 19.

<table>
<thead>
<tr><th rowspan="2">power</th><th rowspan="2">phase</th><th rowspan="2">command</th><th colspan="3">BN254</th><th colspan="3">BLS12-381</th></tr>
<tr><th align="right">snarkrs cpu (s)</th><th align="right">snarkrs cuda (s)</th><th align="right">snarkjs 0.8.1 (s)</th><th align="right">snarkrs cpu (s)</th><th align="right">snarkrs cuda (s)</th><th align="right">snarkjs 0.8.1 (s)</th></tr>
</thead>
<tbody>
<tr><td rowspan="4">19</td><td rowspan="2">1</td><td><code>powersoftau contribute</code></td><td align="right">29.1</td><td align="right">n/a</td><td align="right">463.5</td><td align="right">54.6</td><td align="right">8.8</td><td align="right">TODO</td></tr>
<tr><td><code>powersoftau verify</code></td><td align="right">3.6</td><td align="right">n/a</td><td align="right">6.2</td><td align="right">6.7</td><td align="right">n/a</td><td align="right">TODO</td></tr>
<tr><td rowspan="2">2</td><td><code>zkey contribute</code></td><td align="right">7.9</td><td align="right">n/a</td><td align="right">78.2</td><td align="right">15.6</td><td align="right">3.0</td><td align="right">TODO</td></tr>
<tr><td><code>zkey verify</code></td><td align="right">2.8</td><td align="right">3.1</td><td align="right">117.6</td><td align="right">4.9</td><td align="right">5.1</td><td align="right">TODO</td></tr>
<tr><td rowspan="4">20</td><td rowspan="2">1</td><td><code>powersoftau contribute</code></td><td align="right">58.1</td><td align="right">n/a</td><td align="right">924.0</td><td align="right">108.7</td><td align="right">17.1</td><td align="right">TODO</td></tr>
<tr><td><code>powersoftau verify</code></td><td align="right">7.1</td><td align="right">n/a</td><td align="right">11.6</td><td align="right">13.4</td><td align="right">n/a</td><td align="right">TODO</td></tr>
<tr><td rowspan="2">2</td><td><code>zkey contribute</code></td><td align="right">15.9</td><td align="right">n/a</td><td align="right">159.7</td><td align="right">31.2</td><td align="right">5.7</td><td align="right">TODO</td></tr>
<tr><td><code>zkey verify</code></td><td align="right">5.5</td><td align="right">5.9</td><td align="right">243.3</td><td align="right">9.3</td><td align="right">9.5</td><td align="right">TODO</td></tr>
<tr><td rowspan="4">21</td><td rowspan="2">1</td><td><code>powersoftau contribute</code></td><td align="right">116.3</td><td align="right">n/a</td><td align="right">TODO</td><td align="right">217.7</td><td align="right">33.9</td><td align="right">TODO</td></tr>
<tr><td><code>powersoftau verify</code></td><td align="right">14.1</td><td align="right">n/a</td><td align="right">TODO</td><td align="right">27.0</td><td align="right">n/a</td><td align="right">TODO</td></tr>
<tr><td rowspan="2">2</td><td><code>zkey contribute</code></td><td align="right">31.7</td><td align="right">n/a</td><td align="right">TODO</td><td align="right">62.4</td><td align="right">11.1</td><td align="right">TODO</td></tr>
<tr><td><code>zkey verify</code></td><td align="right">10.9</td><td align="right">11.1</td><td align="right">TODO</td><td align="right">18.0</td><td align="right">18.4</td><td align="right">TODO</td></tr>
<tr><td rowspan="4">22</td><td rowspan="2">1</td><td><code>powersoftau contribute</code></td><td align="right">232.0</td><td align="right">n/a</td><td align="right">TODO</td><td align="right">437.6</td><td align="right">65.3</td><td align="right">TODO</td></tr>
<tr><td><code>powersoftau verify</code></td><td align="right">28.2</td><td align="right">n/a</td><td align="right">TODO</td><td align="right">53.5</td><td align="right">n/a</td><td align="right">TODO</td></tr>
<tr><td rowspan="2">2</td><td><code>zkey contribute</code></td><td align="right">63.2</td><td align="right">n/a</td><td align="right">TODO</td><td align="right">125.1</td><td align="right">21.5</td><td align="right">TODO</td></tr>
<tr><td><code>zkey verify</code></td><td align="right">21.6</td><td align="right">22.0</td><td align="right">TODO</td><td align="right">35.8</td><td align="right">36.2</td><td align="right">TODO</td></tr>
</tbody>
</table>

## Notes

- **n/a, `powersoftau verify` on the GPU**: the command has no `--backend`; it runs on the CPU.
- **n/a, BN254 contributions on CUDA**: CUDA has no BN254 key scale (BACKENDS.md: a
  contribution goes only to a constant-time ladder, CPU and Metal on both curves, CUDA on
  BLS12-381), and `--backend cuda` refuses the command. BN254's `zkey verify` on CUDA checks the
  CPU's contribution.
- BN254's contributions on Metal are 3.0 to 5.6x faster than the CPU's here. The 12-20 survey
  (`e0b32638`) had them equal, Metal then running the CPU's ladder; BACKENDS.md now describes
  a BN254 ladder on the device beside the CPU's. The load also takes cores from the CPU column.
- `zkey verify --backend metal|cuda` is within 10% of the CPU on both curves (this
  circuit has one term in A and in B a row). The runs were not made with `-v`, so how much of
  the re-run setup reached the device is not recorded.
- Single runs (over 60 s): on the Mac the phase 1 cpu contribution at BN254 power 22 and
  BLS12-381 powers 21 and 22, and snarkjs' BN254 power 19 phase 1 contribution; on the T4 the
  phase 1 cpu contribution from BLS12-381 power 20 and BN254 power 21 up, BLS12-381's power 22
  phase 1 cuda contribution, the phase 2 cpu contribution at BLS12-381 powers 21 and 22 and
  BN254 power 22, and every snarkjs cell except `powersoftau verify`. The raw runs below say
  which.
- Every snarkrs output verified with snarkrs (`Powers of Tau Ok!`, `ZKey Ok!`), the GPU's phase
  1 output untimed on the CPU. snarkjs 0.8.1 accepted snarkrs' outputs too: its timed verify
  cells check snarkrs' cpu output (BN254 powers 19 and 20 on the T4, 19 on the Mac), and an
  untimed `snarkjs powersoftau verify` and `zkey verify` accepted the Mac's power 19 cpu and
  Metal outputs on BLS12-381 and the Metal ones on BN254. No BLS12-381 output from the T4 was
  checked by snarkjs.

### Inputs

Made on the Mac, untimed, and shipped to the T4 through S3.

- Phase 1: `powersoftau new` at the power, then one `contribute`, both curves.
- Phase 2 ptau: BN254 is PPoT `ppot_0080_<power>.ptau` (prepared, 80 contributions). BLS12-381
  is the power 22 file of phase 1 prepared by snarkrs (`prepare phase2 --backend cpu`, 41 min at
  that load), and `truncate --power 19,20,21` for the smaller ones.
- Circuit: a chain of 3 * 2^(power - 2) multiplications, `x[i+1] <== x[i] * x[i] + a`, a public;
  so 0.75 * 2^power constraints and 2 public signals, domain exactly 2^power. Powers 19 and 20
  are circom 2.2.3 `--O1` output; circom took over 30 min on 21 and 22 at this load, so those
  were written by a small script with the same constraints, wires and labels, checked
  constraint for constraint against circom's 19 and 20 (circom orders C's two terms by a hash,
  nothing else differs). Keys: `groth16 setup`.

### Observed along the way

- `powersoftau prepare phase2 --backend metal` on the BLS12-381 power 22 file failed at a
  one-minute load of about 80: 8 attempts of the group FFT pass each ended with "command buffer
  completed (status Completed) but its completion token is ..., the GPU did not run it to its
  end", and the command exited with an error after 13 min. The CPU prepare of the same file
  succeeded.

## Raw runs

`load1` is the one-minute load average read before each run.

### apple-m2-max

| curve | power | phase | command | tool | backend | runs (s) | load1 before each | kept | from |
|---|---:|---:|---|---|---|---|---|---:|---|
| bls12381 | 19 | 1 | contribute | snarkrs | cpu | 23.79, 19.77, 21.14 | 43.65, 42.17, 37.79 | 21.1 | mac |
| bls12381 | 19 | 1 | contribute | snarkrs | metal | 6.68, 6.71, 6.75 | 37.36, 35.34, 34.51 | 6.7 | mac |
| bls12381 | 19 | 1 | verify | snarkrs | cpu | 3.03, 3.00, 2.99 | 31.83, 31.83, 30.16 | 3.0 | mac |
| bls12381 | 19 | 2 | contribute | snarkrs | cpu | 5.96, 5.57, 6.01 | 28.39, 28.52, 29.36 | 6.0 | mac |
| bls12381 | 19 | 2 | contribute | snarkrs | metal | 1.88, 1.94, 1.85 | 28.77, 28.71, 28.71 | 1.9 | mac |
| bls12381 | 19 | 2 | verify | snarkrs | cpu | 1.92, 1.78, 1.72 | 28.89, 28.89, 28.89 | 1.8 | mac |
| bls12381 | 19 | 2 | verify | snarkrs | metal | 1.79, 1.81, 1.85 | 27.06, 27.06, 27.06 | 1.8 | mac |
| bls12381 | 20 | 1 | contribute | snarkrs | cpu | 38.20, 38.04, 39.16 | 25.93, 24.93, 25.04 | 38.2 | mac |
| bls12381 | 20 | 1 | contribute | snarkrs | metal | 13.22, 14.16, 13.45 | 30.44, 29.72, 29.25 | 13.5 | mac |
| bls12381 | 20 | 1 | verify | snarkrs | cpu | 5.92, 6.01, 5.91 | 28.80, 27.13, 26.40 | 5.9 | mac |
| bls12381 | 20 | 2 | contribute | snarkrs | cpu | 11.79, 10.89, 11.57 | 22.68, 22.77, 22.90 | 11.6 | mac |
| bls12381 | 20 | 2 | contribute | snarkrs | metal | 3.69, 3.72, 3.67 | 21.43, 21.43, 21.15 | 3.7 | mac |
| bls12381 | 20 | 2 | verify | snarkrs | cpu | 3.59, 3.20, 3.31 | 21.30, 21.30, 20.88 | 3.3 | mac |
| bls12381 | 20 | 2 | verify | snarkrs | metal | 3.45, 3.29, 3.33 | 19.52, 19.52, 19.16 | 3.3 | mac |
| bls12381 | 21 | 1 | contribute | snarkrs | cpu | 76.73 | 18.03 | 76.7 | mac |
| bls12381 | 21 | 1 | contribute | snarkrs | metal | 26.79, 26.68, 26.44 | 23.03, 24.50, 20.71 | 26.7 | mac |
| bls12381 | 21 | 1 | verify | snarkrs | cpu | 12.82, 26.72, 23.59 | 22.86, 21.65, 25.84 | 23.6 | mac |
| bls12381 | 21 | 2 | contribute | snarkrs | cpu | 35.14, 27.56, 36.43 | 27.13, 27.94, 27.56 | 35.1 | mac |
| bls12381 | 21 | 2 | contribute | snarkrs | metal | 10.12, 10.00, 9.37 | 32.32, 35.43, 38.64 | 10.0 | mac |
| bls12381 | 21 | 2 | verify | snarkrs | cpu | 10.45, 7.52, 7.75 | 37.08, 36.46, 35.22 | 7.8 | mac |
| bls12381 | 21 | 2 | verify | snarkrs | metal | 7.44, 7.08, 8.16 | 32.66, 31.73, 29.89 | 7.4 | mac |
| bls12381 | 22 | 1 | contribute | snarkrs | cpu | 204.28 | 29.34 | 204.3 | mac |
| bls12381 | 22 | 1 | contribute | snarkrs | metal | 56.96, 55.67, 53.57 | 39.90, 39.93, 29.75 | 55.7 | mac |
| bls12381 | 22 | 1 | verify | snarkrs | cpu | 24.09, 23.66, 23.65 | 28.02, 24.61, 20.31 | 23.7 | mac |
| bls12381 | 22 | 2 | contribute | snarkrs | cpu | 47.30, 45.93, 45.39 | 15.77, 22.41, 25.76 | 45.9 | mac |
| bls12381 | 22 | 2 | contribute | snarkrs | metal | 14.79, 14.92, 14.88 | 26.49, 25.37, 27.20 | 14.9 | mac |
| bls12381 | 22 | 2 | verify | snarkrs | cpu | 13.61, 12.86, 13.04 | 26.50, 25.77, 24.07 | 13.0 | mac |
| bls12381 | 22 | 2 | verify | snarkrs | metal | 13.43, 13.58, 13.05 | 23.39, 23.07, 22.32 | 13.4 | mac |
| bn254 | 19 | 1 | contribute | snarkjs | - | 142.37 | 21.86 | 142.4 | mac |
| bn254 | 19 | 1 | contribute | snarkrs | cpu | 13.35, 11.20, 9.64 | 25.39, 26.94, 27.30 | 11.2 | mac |
| bn254 | 19 | 1 | contribute | snarkrs | metal | 4.31, 3.55, 3.58 | 28.54, 29.13, 27.52 | 3.6 | mac |
| bn254 | 19 | 1 | verify | snarkjs | - | 2.19, 2.15, 2.14 | 22.09, 21.12, 21.12 | 2.1 | mac |
| bn254 | 19 | 1 | verify | snarkrs | cpu | 1.98, 2.34, 2.65 | 27.52, 27.48, 27.48 | 2.3 | mac |
| bn254 | 19 | 2 | contribute | snarkjs | - | 24.04, 25.52, 24.77 | 21.12, 20.17, 22.11 | 24.8 | mac |
| bn254 | 19 | 2 | contribute | snarkrs | cpu | 3.97, 3.64, 3.42 | 27.28, 27.82, 27.99 | 3.6 | mac |
| bn254 | 19 | 2 | contribute | snarkrs | metal | 0.81, 0.75, 0.76 | 27.99, 27.99, 28.31 | 0.76 | mac |
| bn254 | 19 | 2 | verify | snarkjs | - | 36.93, 35.98, 35.75 | 24.70, 25.33, 23.21 | 36.0 | mac |
| bn254 | 19 | 2 | verify | snarkrs | cpu | 0.93, 0.89, 0.88 | 28.31, 28.31, 28.31 | 0.89 | mac |
| bn254 | 19 | 2 | verify | snarkrs | metal | 2.48, 0.94, 0.92 | 28.31, 28.29, 28.29 | 0.94 | mac |
| bn254 | 20 | 1 | contribute | snarkrs | cpu | 21.70, 31.55, 30.12 | 28.29, 26.05, 29.54 | 30.1 | mac |
| bn254 | 20 | 1 | contribute | snarkrs | metal | 8.97, 9.14, 8.74 | 32.56, 31.48, 33.92 | 9.0 | mac |
| bn254 | 20 | 1 | verify | snarkrs | cpu | 3.60, 5.85, 6.92 | 39.01, 37.88, 37.81 | 5.8 | mac |
| bn254 | 20 | 2 | contribute | snarkrs | cpu | 9.84, 8.01, 7.69 | 35.92, 38.17, 38.23 | 8.0 | mac |
| bn254 | 20 | 2 | contribute | snarkrs | metal | 1.46, 1.78, 1.80 | 37.98, 37.98, 36.30 | 1.8 | mac |
| bn254 | 20 | 2 | verify | snarkrs | cpu | 3.36, 3.31, 3.21 | 36.30, 36.68, 36.68 | 3.3 | mac |
| bn254 | 20 | 2 | verify | snarkrs | metal | 3.89, 2.67, 3.01 | 36.78, 34.56, 34.56 | 3.0 | mac |
| bn254 | 21 | 1 | contribute | snarkrs | cpu | 59.26, 47.17, 46.23 | 34.11, 34.67, 32.20 | 47.2 | mac |
| bn254 | 21 | 1 | contribute | snarkrs | metal | 13.73, 12.75, 12.92 | 33.82, 32.78, 32.46 | 12.9 | mac |
| bn254 | 21 | 1 | verify | snarkrs | cpu | 5.16, 4.85, 4.91 | 30.37, 29.78, 28.99 | 4.9 | mac |
| bn254 | 21 | 2 | contribute | snarkrs | cpu | 12.78, 12.02, 12.72 | 28.54, 27.81, 30.34 | 12.7 | mac |
| bn254 | 21 | 2 | contribute | snarkrs | metal | 2.85, 2.88, 2.85 | 31.94, 31.94, 31.54 | 2.9 | mac |
| bn254 | 21 | 2 | verify | snarkrs | cpu | 4.48, 3.69, 3.71 | 31.54, 31.18, 29.80 | 3.7 | mac |
| bn254 | 21 | 2 | verify | snarkrs | metal | 4.09, 3.66, 3.61 | 29.34, 27.55, 27.55 | 3.7 | mac |
| bn254 | 22 | 1 | contribute | snarkrs | cpu | 82.96 | 27.66 | 83.0 | mac |
| bn254 | 22 | 1 | contribute | snarkrs | metal | 27.97, 28.11, 26.09 | 27.42, 29.74, 30.76 | 28.0 | mac |
| bn254 | 22 | 1 | verify | snarkrs | cpu | 9.97, 10.97, 11.30 | 29.28, 27.52, 25.58 | 11.0 | mac |
| bn254 | 22 | 2 | contribute | snarkrs | cpu | 41.94, 34.39, 34.05 | 22.98, 29.12, 31.81 | 34.4 | mac |
| bn254 | 22 | 2 | contribute | snarkrs | metal | 6.30, 6.10, 6.12 | 56.52, 57.04, 54.79 | 6.1 | mac |
| bn254 | 22 | 2 | verify | snarkrs | cpu | 9.63, 7.09, 6.98 | 57.75, 59.13, 55.92 | 7.1 | mac |
| bn254 | 22 | 2 | verify | snarkrs | metal | 7.06, 7.07, 6.84 | 53.76, 51.05, 48.97 | 7.1 | mac |

### g4dn.2xlarge (BN254 from i-03b1ffac8c681dd1b, BLS12-381 from i-02dba5d966ce7f6a4)

| curve | power | phase | command | tool | backend | runs (s) | load1 before each | kept | from |
|---|---:|---:|---|---|---|---|---|---:|---|
| bls12381 | 19 | 1 | contribute | snarkrs | cpu | 54.54, 54.63, 54.61 | 5.66, 7.43, 8.06 | 54.6 | boxB |
| bls12381 | 19 | 1 | contribute | snarkrs | cuda | 8.73, 8.78, 8.79 | 8.10, 7.15, 6.82 | 8.8 | boxB |
| bls12381 | 19 | 1 | verify | snarkrs | cpu | 6.64, 6.70, 6.72 | 6.07, 5.83, 5.32 | 6.7 | boxB |
| bls12381 | 19 | 2 | contribute | snarkrs | cpu | 15.58, 15.62, 15.65 | 5.33, 5.71, 6.15 | 15.6 | boxB |
| bls12381 | 19 | 2 | contribute | snarkrs | cuda | 3.01, 3.03, 3.02 | 6.56, 6.56, 6.20 | 3.0 | boxB |
| bls12381 | 19 | 2 | verify | snarkrs | cpu | 4.88, 4.87, 4.89 | 6.34, 6.47, 6.60 | 4.9 | boxB |
| bls12381 | 19 | 2 | verify | snarkrs | cuda | 5.13, 5.14, 5.16 | 6.71, 6.81, 6.91 | 5.1 | boxB |
| bls12381 | 20 | 1 | contribute | snarkrs | cpu | 108.67 | 7.00 | 108.7 | boxB |
| bls12381 | 20 | 1 | contribute | snarkrs | cuda | 17.07, 17.08, 17.09 | 8.11, 6.29, 5.48 | 17.1 | boxB |
| bls12381 | 20 | 1 | verify | snarkrs | cpu | 13.58, 13.42, 13.34 | 4.93, 5.40, 5.13 | 13.4 | boxB |
| bls12381 | 20 | 2 | contribute | snarkrs | cpu | 31.20, 31.16, 31.22 | 4.75, 6.24, 6.93 | 31.2 | boxB |
| bls12381 | 20 | 2 | contribute | snarkrs | cuda | 5.69, 5.70, 5.70 | 7.35, 7.41, 7.45 | 5.7 | boxB |
| bls12381 | 20 | 2 | verify | snarkrs | cpu | 9.32, 9.33, 9.32 | 6.61, 6.24, 5.65 | 9.3 | boxB |
| bls12381 | 20 | 2 | verify | snarkrs | cuda | 9.54, 9.49, 9.63 | 6.10, 5.91, 6.23 | 9.5 | boxB |
| bls12381 | 21 | 1 | contribute | snarkrs | cpu | 217.71 | 6.50 | 217.7 | boxB |
| bls12381 | 21 | 1 | contribute | snarkrs | cuda | 33.57, 33.95, 33.91 | 8.47, 5.54, 4.33 | 33.9 | boxB |
| bls12381 | 21 | 1 | verify | snarkrs | cpu | 26.95, 27.08, 26.81 | 3.52, 4.30, 4.16 | 27.0 | boxB |
| bls12381 | 21 | 2 | contribute | snarkrs | cpu | 62.39 | 4.19 | 62.4 | boxB |
| bls12381 | 21 | 2 | contribute | snarkrs | cuda | 11.08, 11.06, 11.05 | 6.74, 6.09, 5.38 | 11.1 | boxB |
| bls12381 | 21 | 2 | verify | snarkrs | cpu | 18.03, 17.97, 18.13 | 4.78, 4.91, 5.31 | 18.0 | boxB |
| bls12381 | 21 | 2 | verify | snarkrs | cuda | 18.45, 18.46, 18.21 | 5.42, 6.22, 5.99 | 18.4 | boxB |
| bls12381 | 22 | 1 | contribute | snarkrs | cpu | 437.55 | 5.44 | 437.6 | boxB |
| bls12381 | 22 | 1 | contribute | snarkrs | cuda | 65.27 | 7.36 | 65.3 | boxB |
| bls12381 | 22 | 1 | verify | snarkrs | cpu | 53.82, 53.54, 53.38 | 4.92, 4.59, 5.39 | 53.5 | boxB |
| bls12381 | 22 | 2 | contribute | snarkrs | cpu | 125.09 | 5.74 | 125.1 | boxB |
| bls12381 | 22 | 2 | contribute | snarkrs | cuda | 21.33, 21.48, 21.48 | 7.83, 8.36, 7.46 | 21.5 | boxB |
| bls12381 | 22 | 2 | verify | snarkrs | cpu | 41.12, 35.60, 35.78 | 7.57, 7.52, 7.86 | 35.8 | boxB |
| bls12381 | 22 | 2 | verify | snarkrs | cuda | 36.23, 36.24, 35.72 | 7.71, 7.96, 7.92 | 36.2 | boxB |
| bn254 | 19 | 1 | contribute | snarkjs | - | 463.46 | 7.55 | 463.5 | boxA |
| bn254 | 19 | 1 | contribute | snarkrs | cpu | 29.11, 29.12, 29.17 | 1.91, 4.68, 6.23 | 29.1 | boxA |
| bn254 | 19 | 1 | verify | snarkjs | - | 6.24, 6.23, 6.28 | 7.78, 7.80, 7.31 | 6.2 | boxA |
| bn254 | 19 | 1 | verify | snarkrs | cpu | 3.58, 3.57, 3.61 | 6.43, 6.43, 6.07 | 3.6 | boxA |
| bn254 | 19 | 2 | contribute | snarkjs | - | 78.21 | 7.37 | 78.2 | boxA |
| bn254 | 19 | 2 | contribute | snarkrs | cpu | 7.93, 7.94, 7.95 | 6.31, 6.44, 6.68 | 7.9 | boxA |
| bn254 | 19 | 2 | verify | snarkjs | - | 117.60 | 7.84 | 117.6 | boxA |
| bn254 | 19 | 2 | verify | snarkrs | cpu | 2.80, 2.81, 2.82 | 6.79, 6.41, 6.61 | 2.8 | boxA |
| bn254 | 19 | 2 | verify | snarkrs | cuda | 3.14, 3.15, 3.16 | 6.61, 6.81, 6.81 | 3.1 | boxA |
| bn254 | 20 | 1 | contribute | snarkjs | - | 923.96 | 6.35 | 924.0 | boxA |
| bn254 | 20 | 1 | contribute | snarkrs | cpu | 58.09, 58.13, 58.23 | 7.06, 7.20, 8.16 | 58.1 | boxA |
| bn254 | 20 | 1 | verify | snarkjs | - | 11.59, 11.61, 11.64 | 7.23, 7.43, 7.56 | 11.6 | boxA |
| bn254 | 20 | 1 | verify | snarkrs | cpu | 7.09, 7.06, 7.05 | 8.17, 7.67, 7.72 | 7.1 | boxA |
| bn254 | 20 | 2 | contribute | snarkjs | - | 159.68 | 7.71 | 159.7 | boxA |
| bn254 | 20 | 2 | contribute | snarkrs | cpu | 15.83, 15.87, 15.87 | 7.75, 7.87, 7.35 | 15.9 | boxA |
| bn254 | 20 | 2 | verify | snarkjs | - | 243.31 | 8.06 | 243.3 | boxA |
| bn254 | 20 | 2 | verify | snarkrs | cpu | 5.45, 5.48, 5.51 | 7.49, 7.53, 7.01 | 5.5 | boxA |
| bn254 | 20 | 2 | verify | snarkrs | cuda | 5.87, 5.86, 5.82 | 7.25, 6.75, 6.85 | 5.9 | boxA |
| bn254 | 21 | 1 | contribute | snarkrs | cpu | 116.31 | 6.94 | 116.3 | boxA |
| bn254 | 21 | 1 | verify | snarkrs | cpu | 14.11, 14.08, 14.08 | 7.73, 7.49, 7.57 | 14.1 | boxA |
| bn254 | 21 | 2 | contribute | snarkrs | cpu | 31.65, 31.73, 31.78 | 7.19, 7.66, 7.80 | 31.7 | boxA |
| bn254 | 21 | 2 | verify | snarkrs | cpu | 10.81, 10.88, 10.85 | 7.40, 7.02, 7.31 | 10.9 | boxA |
| bn254 | 21 | 2 | verify | snarkrs | cuda | 11.13, 11.13, 11.17 | 6.90, 7.07, 6.65 | 11.1 | boxA |
| bn254 | 22 | 1 | contribute | snarkrs | cpu | 232.01 | 6.86 | 232.0 | boxA |
| bn254 | 22 | 1 | verify | snarkrs | cpu | 28.20, 28.24, 28.18 | 8.16, 7.92, 6.92 | 28.2 | boxA |
| bn254 | 22 | 2 | contribute | snarkrs | cpu | 63.24 | 6.52 | 63.2 | boxA |
| bn254 | 22 | 2 | verify | snarkrs | cpu | 21.80, 21.60, 21.62 | 7.49, 7.19, 6.98 | 21.6 | boxA |
| bn254 | 22 | 2 | verify | snarkrs | cuda | 22.07, 21.91, 22.00 | 7.33, 7.77, 7.32 | 22.0 | boxA |

### g4dn.2xlarge, the BLS12-381 power 22 repeat on i-03b0fc2d658d81aec

| curve | power | phase | command | tool | backend | runs (s) | load1 before each | kept | from |
|---|---:|---:|---|---|---|---|---|---:|---|
| bls12381 | 22 | 1 | contribute | snarkrs | cpu | 433.73 | 6.48 | 433.7 | boxC |
| bls12381 | 22 | 1 | contribute | snarkrs | cuda | 65.05 | 7.27 | 65.1 | boxC |
| bls12381 | 22 | 1 | verify | snarkrs | cpu | 53.15, 53.36, 53.09 | 4.73, 5.25, 5.27 | 53.1 | boxC |
| bls12381 | 22 | 2 | contribute | snarkrs | cpu | 124.53 | 4.96 | 124.5 | boxC |
| bls12381 | 22 | 2 | contribute | snarkrs | cuda | 21.28, 21.59, 21.53 | 7.32, 7.33, 6.41 | 21.5 | boxC |
| bls12381 | 22 | 2 | verify | snarkrs | cpu | 35.55, 35.61, 35.36 | 6.99, 6.60, 6.72 | 35.6 | boxC |
| bls12381 | 22 | 2 | verify | snarkrs | cuda | 36.10, 35.80, 35.82 | 6.56, 7.06, 6.49 | 35.8 | boxC |
