#!/usr/bin/env python3
"""One participant's round of a large ceremony, timed: phase 1 and phase 2 contribute and verify.

usage: ceremony-rounds.py IN OUT --gpu metal|cuda [--tools snarkrs,snarkjs] [--curves ...]
                          [--powers ...] [--snarkjs-cap-min 90]

IN/<curve>/ holds, for each power p, made beforehand and not timed:
  p1_<p>.ptau          unprepared, `new` and one contribution
  final_<p>.ptau       prepared, the ptau the phase 2 key was set up from
  chain_<p>.r1cs       the circuit, domain exactly 2^p
  chain_<p>_0000.zkey  `groth16 setup` of it

A cell is a command, a tool and a backend. Its wall clock is taken once; under 60 s it is taken
twice more and the median kept. Each run is a line of OUT/runs.csv with the load averages read
just before it. Every verify, timed or not, must pass: snarkrs' gpu contribution is verified
untimed with the cpu, and snarkjs' verify cells check snarkrs' cpu output, so they double as the
cross-check. On BN254 CUDA verifies the cpu's key, having no contribution of its own. snarkjs runs under a cap and a run that hits it is recorded with rc 124.

SNARKRS and SNARKJS name the two binaries.
"""
import argparse
import csv
import os
from pathlib import Path
import secrets
import statistics
import subprocess
import sys
import time

CURVES = {"bn254": "bn128", "bls12381": "bls12381"}


def load():
    try:
        return Path("/proc/loadavg").read_text().split()[:3]
    except OSError:
        out = subprocess.run(["sysctl", "-n", "vm.loadavg"], capture_output=True, text=True).stdout
        return out.strip("{} \n").split()[:3]


class Rounds:
    def __init__(self, args):
        self.a = args
        self.snarkrs = os.environ.get("SNARKRS", "snarkrs")
        self.snarkjs = os.environ.get("SNARKJS", "snarkjs")
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / "runs.csv"
        new = not path.exists()
        self.csv = path.open("a", newline="")
        self.w = csv.writer(self.csv)
        if new:
            self.w.writerow(["curve", "power", "phase", "command", "tool", "backend", "run",
                             "seconds", "rc", "load1", "load5", "load15", "utc"])
        self.failed = []

    def run(self, key, argv, expect, cap=None):
        """One timed run; returns (seconds, rc). The log keeps stdout and stderr."""
        log = self.out / "logs" / ("-".join(map(str, key)) + ".log")
        log.parent.mkdir(exist_ok=True)
        l1, l5, l15 = load()
        utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with log.open("a") as f:
            f.write(f"$ {' '.join(map(str, argv))}\n")
            f.flush()
            t0 = time.perf_counter()
            try:
                rc = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    timeout=cap).returncode
            except subprocess.TimeoutExpired:
                rc = 124
            dt = time.perf_counter() - t0
            f.write(f"# rc={rc} seconds={dt:.3f}\n")
        if rc == 0 and expect and expect not in log.read_text():
            rc = 1
        self.w.writerow([*key, f"{dt:.3f}", rc, l1, l5, l15, utc])
        self.csv.flush()
        print(f"{' '.join(map(str, key))}: {dt:.2f} s rc={rc} load {l1}", flush=True)
        if rc:
            self.failed.append(" ".join(map(str, key)))
        return dt, rc

    def cell(self, key, argv, expect=None, cap=None):
        dt, rc = self.run((*key, 1), argv, expect, cap)
        if rc == 0 and dt < 60:
            times = [dt] + [self.run((*key, i), argv, expect, cap)[0] for i in (2, 3)]
            dt = statistics.median(times)
        return dt, rc

    def entropy(self):
        return "-e=" + secrets.token_hex(16)

    def power(self, curve, p, tools):
        src = Path(self.a.inp) / curve
        d = self.out / "files" / curve
        d.mkdir(parents=True, exist_ok=True)
        gpu = self.a.gpu
        r1cs, final = src / f"chain_{p}.r1cs", src / f"final_{p}.ptau"
        rs = self.snarkrs
        cap = self.a.snarkjs_cap_min * 60
        # CUDA has no BN254 key scale, so a BN254 contribution refuses --backend cuda.
        keyscale = ("cpu", gpu) if (curve, gpu) != ("bn254", "cuda") else ("cpu",)
        if "snarkrs" in tools:
            for b in keyscale:
                self.cell((curve, p, 1, "contribute", "snarkrs", b),
                          [rs, "powersoftau", "contribute", src / f"p1_{p}.ptau", d / f"p1_{p}_{b}.ptau",
                           "-n=bench", self.entropy(), "--backend", b])
            self.cell((curve, p, 1, "verify", "snarkrs", "cpu"),
                      [rs, "powersoftau", "verify", d / f"p1_{p}_cpu.ptau"], "Powers of Tau Ok")
            if gpu in keyscale:
                self.run((curve, p, 1, "verify-untimed", "snarkrs", gpu, 1),
                         [rs, "powersoftau", "verify", d / f"p1_{p}_{gpu}.ptau"], "Powers of Tau Ok")
            for b in keyscale:
                self.cell((curve, p, 2, "contribute", "snarkrs", b),
                          [rs, "zkey", "contribute", src / f"chain_{p}_0000.zkey", d / f"chain_{p}_{b}.zkey",
                           "-n=bench", self.entropy(), "--backend", b])
            for b in ("cpu", gpu):
                self.cell((curve, p, 2, "verify", "snarkrs", b),
                          [rs, "zkey", "verify", "r1cs", r1cs, final,
                           d / f"chain_{p}_{b if b in keyscale else 'cpu'}.zkey",
                           "--backend", b], "ZKey Ok")
        if "snarkjs" in tools:
            sj = self.snarkjs
            self.cell((curve, p, 1, "contribute", "snarkjs", "-"),
                      [sj, "powersoftau", "contribute", src / f"p1_{p}.ptau", d / f"p1_{p}_snarkjs.ptau",
                       "--name=bench", self.entropy()], cap=cap)
            (d / f"p1_{p}_snarkjs.ptau").unlink(missing_ok=True)
            self.cell((curve, p, 1, "verify", "snarkjs", "-"),
                      [sj, "powersoftau", "verify", d / f"p1_{p}_cpu.ptau"], "Powers of Tau Ok", cap=cap)
            self.cell((curve, p, 2, "contribute", "snarkjs", "-"),
                      [sj, "zkey", "contribute", src / f"chain_{p}_0000.zkey", d / f"chain_{p}_snarkjs.zkey",
                       "--name=bench", self.entropy()], cap=cap)
            (d / f"chain_{p}_snarkjs.zkey").unlink(missing_ok=True)
            self.cell((curve, p, 2, "verify", "snarkjs", "-"),
                      [sj, "zkey", "verify", r1cs, final, d / f"chain_{p}_cpu.zkey"], "ZKey Ok", cap=cap)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--gpu", required=True, choices=["metal", "cuda"])
    ap.add_argument("--tools", default="snarkrs,snarkjs")
    ap.add_argument("--curves", default="bn254,bls12381")
    ap.add_argument("--powers", default="19,20,21,22")
    ap.add_argument("--snarkjs-cap-min", type=float, default=90)
    a = ap.parse_args()
    r = Rounds(a)
    tools = a.tools.split(",")
    for curve in a.curves.split(","):
        assert curve in CURVES, curve
        for p in map(int, a.powers.split(",")):
            r.power(curve, p, tools)
    if r.failed:
        print("FAILED: " + "; ".join(r.failed))
        return 1
    print("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
