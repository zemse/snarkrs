#!/usr/bin/env python3
"""The audit table of security/README.md from `branches.py --lines --table` outputs.

    summary.py LABEL=FILE [LABEL=FILE ..]

Groups the functions of each output by what they are (GROUPS, first match wins), adds up
every copy the binary holds of each, and prints one Markdown row per group and file:
bodies, instructions, conditional branches by class, indirect transfers by class, and a
verdict: pass with nothing secret, else the finding (40 for the IFMA ladder's prefilter, 39
for a lookup).
"""
import collections
import re
import sys

GROUPS = [
    ("BN254 IFMA lanes, G1", r"glv::secret::lanes::\w+::<\[core::core_arch::x86::__m512i; 5\]>"),
    ("BN254 IFMA lanes, G2", r"glv::secret::lanes::\w+::<snarkrs_msm::ifma::V2>|ifma::V2 as snarkrs_msm::glv::batch::lanes::Blk"),
    ("BN254 IFMA `invert_secret`, `leave`", r"snarkrs_msm::ifma::invert_secret|as snarkrs_msm::ifma::Lanes>::leave"),
    ("BN254 device host: powers, split, normalize", r"glv::secret::device::|snarkrs_metal::ceremony::(secret::|CeremonyKernels>::secret_)"),
    ("BN254 ladder, G1", r"glv::secret::.*(bn254::curves::g1|RawFq[,>])"),
    ("BN254 ladder, G2", r"glv::secret::.*(bn254::curves::g2|RawFq2[,>])"),
    ("BN254 split", r"glv::decompose4?_limbs"),
    ("BN254 safegcd `inv_mod_secret`", r"raw::inv::inv_mod_secret"),
    ("BLS12-381 IFMA `pop`, `mul_wide`, `sqr_wide`, `leave`", r"ifma::(ladder::pop|mul_wide|sqr_wide)|ifma::Lanes>::leave"),
    ("BLS12-381 IFMA ladder, G1", r"ifma::ladder::.*g1::Config"),
    ("BLS12-381 IFMA ladder, G2", r"ifma::ladder::.*g2::Config"),
    ("BLS12-381 IFMA `invert_fixed`", r"ifma::ladder::invert_fixed"),
    ("BLS12-381 scalar ladder, G1", r"bls12_381::batch::secret::.*g1::Config"),
    ("BLS12-381 scalar ladder, G2", r"bls12_381::batch::secret::.*g2::Config"),
    ("BLS12-381 split", r"bls12_381::batch::secret::split_(lambda|z)"),
    ("BLS12-381 safegcd `RawFq::inv_ct`", r"bls12_381::raw::RawFq>::inv_ct$"),
    ("Device host: powers, split, normalize", r"bls12_381::accel::secret::|(metal|cuda)::bls12_381::ceremony"),
    ("Key and header: draw, pubkey, delta, 1/delta", r"snarkrs_ceremony::(secret::invert|transcript::)|CeremonyCurve>::secret_"),
    ("CPU dispatch `apply_secret_key`", r"apply_secret_key"),
]
CLASSES = ["loop", "check", "runtime", "public", "documented", "secret", "unlisted"]


def parse(path):
    groups = collections.OrderedDict((g, collections.Counter()) for g, _ in GROUPS)
    cur = None
    for line in open(path):
        if not line.startswith(" "):
            name = re.sub(r" #\d+$", "", line.strip())
            cur = next((groups[g] for g, pat in GROUPS if re.search(pat, name)), None)
            if cur is not None and name != "total":
                cur["bodies"] += 1
            continue
        if cur is None:
            continue
        m = re.match(r"  instructions (\d+), conditional branches (\d+), indirect (\d+)", line)
        if m:
            cur["instructions"] += int(m.group(1))
            cur["cond"] += int(m.group(2))
            cur["indirect"] += int(m.group(3))
        m = re.match(r"    (cond|indirect|index)\s+(.*)", line)
        if m:
            for part in m.group(2).split(", "):
                cls, n = part.rsplit(" ", 1)
                cur[(m.group(1), cls)] += int(n)
    return groups


def cell(c, kind):
    return " / ".join(str(c[(kind, k)]) for k in CLASSES[:-1])


print("| Function group | Build | Bodies | Instructions | Conditional branches | loop / check / runtime / public / documented / secret | Indirect: runtime / public / documented / secret | Verdict |")
print("|---|---|---|---|---|---|---|---|")
tables = [(a.split("=", 1)[0], parse(a.split("=", 1)[1])) for a in sys.argv[1:]]
for g, _ in GROUPS:
    for label, t in tables:
        c = t[g]
        if not c["bodies"]:
            continue
        assert not c[("cond", "unlisted")] and not c[("indirect", "unlisted")], (g, label)
        ind = " / ".join(str(c[("indirect", k)] + (c[("indirect", "loop")] + c[("indirect", "check")] if k == "runtime" else 0)) for k in CLASSES[2:-1])
        bad = c[("cond", "secret")] + c[("indirect", "secret")]
        verdict = "pass" if not bad else "**fail**, finding %d" % (40 if "IFMA" in g else 39)
        print("| %s | %s | %d | %d | %d | %s | %s | %s |" % (g, label, c["bodies"], c["instructions"], c["cond"], cell(c, "cond"), ind, verdict))
