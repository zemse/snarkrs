pragma circom 2.0.0;

// The nullifier hash and Merkle root Withdraw(20) checks its public inputs against, as
// outputs 1 and 2, so tornado.js can take them from one witness run on whatever field this
// is compiled for. withdraw_lib.circom is withdraw.circom without its main.
include "withdraw_lib.circom";

template TornadoHashes(levels) {
    signal input nullifier;
    signal input secret;
    signal input pathElements[levels];
    signal input pathIndices[levels];
    signal output nullifierHash;
    signal output root;

    component hasher = CommitmentHasher();
    hasher.nullifier <== nullifier;
    hasher.secret <== secret;
    nullifierHash <== hasher.nullifierHash;

    // MerkleTreeChecker's walk, with the root as an output instead of a check
    component selectors[levels];
    component hashers[levels];
    for (var i = 0; i < levels; i++) {
        selectors[i] = DualMux();
        selectors[i].in[0] <== i == 0 ? hasher.commitment : hashers[i - 1].hash;
        selectors[i].in[1] <== pathElements[i];
        selectors[i].s <== pathIndices[i];

        hashers[i] = HashLeftRight();
        hashers[i].left <== selectors[i].out[0];
        hashers[i].right <== selectors[i].out[1];
    }
    root <== hashers[levels - 1].hash;
}

component main = TornadoHashes(20);
