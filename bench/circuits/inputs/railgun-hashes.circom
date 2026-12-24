pragma circom 2.0.0;

// circomlib's Poseidon at every arity JoinSplit hashes with, as outputs 1 to 5 (arity 2, 3,
// 4, 5 and 16), so railgun.js can take any of them from one witness run on whatever field
// this is compiled for. Unused inputs are zero.
include "poseidon.circom";

template RailgunHashes() {
    signal input in2[2];
    signal input in3[3];
    signal input in4[4];
    signal input in5[5];
    signal input in16[16];
    signal output out2;
    signal output out3;
    signal output out4;
    signal output out5;
    signal output out16;

    component p2 = Poseidon(2);
    component p3 = Poseidon(3);
    component p4 = Poseidon(4);
    component p5 = Poseidon(5);
    component p16 = Poseidon(16);
    for (var i = 0; i < 2; i++) p2.inputs[i] <== in2[i];
    for (var i = 0; i < 3; i++) p3.inputs[i] <== in3[i];
    for (var i = 0; i < 4; i++) p4.inputs[i] <== in4[i];
    for (var i = 0; i < 5; i++) p5.inputs[i] <== in5[i];
    for (var i = 0; i < 16; i++) p16.inputs[i] <== in16[i];
    out2 <== p2.out;
    out3 <== p3.out;
    out4 <== p4.out;
    out5 <== p5.out;
    out16 <== p16.out;
}

component main = RailgunHashes();
