pragma circom 2.0.0;

template Main() {
    signal input a;
    signal input b;
    signal input c;
    signal output out;
    signal t;
    t <== a * b;
    out <== t * c;
}

component main {public [a, b]} = Main();
