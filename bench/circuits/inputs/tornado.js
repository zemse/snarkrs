// Emit input.json for Withdraw(20) on the field tornado-hashes.circom was compiled for.
//
// The withdraw circuit checks two public inputs against hashes it computes: the nullifier
// hash (Pedersen over BabyJubJub) and the Merkle root (MiMCSponge up 20 levels). Both are
// field arithmetic with circomlib's BN254 constants, so on another field they are other
// functions, and circomlibjs only knows BN254. The circuit's own templates, compiled for the
// target field, are the only reference that cannot drift from what the prover checks.
//
// The note, path and the four fee fields are kept from the BN254 input. Only the two hashes
// are recomputed.
//
// usage: node tornado.js <tornado-hashes_js dir> <base input.json> [out]
const fs = require("fs");
const path = require("path");

async function main() {
  const [dir, base, out] = process.argv.slice(2);
  if (!dir || !base) throw new Error("usage: node tornado.js <tornado-hashes_js dir> <base input.json> [out]");
  const input = JSON.parse(fs.readFileSync(base, "utf8"));
  const builder = require(path.resolve(dir, "witness_calculator.js"));
  const wc = await builder(fs.readFileSync(path.join(dir, "tornado-hashes.wasm")));
  const w = await wc.calculateWitness(
    {
      nullifier: input.nullifier,
      secret: input.secret,
      pathElements: input.pathElements,
      pathIndices: input.pathIndices,
    },
    true
  );
  // outputs come first after the constant 1, in declaration order
  input.nullifierHash = w[1].toString();
  input.root = w[2].toString();
  fs.writeFileSync(out || "input.json", JSON.stringify(input, null, 2) + "\n");
  console.log(`root ${input.root}\nnullifierHash ${input.nullifierHash}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
