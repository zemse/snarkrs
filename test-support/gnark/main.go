// Command gnark-fixture writes a toy gnark v0.14.0 Groth16 fixture for snarkrs-gnark, on
// BN254 or BLS12-381, and verifies a proof against a gnark verifying key with gnark's own
// groth16.Verify.
//
//	go run . [-curve bn254|bls12-381] gen <dir>
//	go run . [-curve bn254|bls12-381] r1cs <circuit.r1cs>
//	go run . [-curve bn254|bls12-381] verify <vk.bin> <public.bin> <proof.bin>
//
// The curve is BN254 unless -curve says otherwise. toy/ is the BN254 fixture and
// toy-bls12-381/ the BLS12-381 one, both written by gen.
//
// gen writes, into <dir>:
//
//	pk.dump     ProvingKey.WriteDump
//	vk.bin      VerifyingKey.WriteTo (compressed points)
//	witness.bin unsafe.WriteMarker, then unsafe.WriteSlice of W (every wire, W[0] = 1),
//	            Aw and Bw (A.w and B.w per constraint), as []fr.Element
//	public.bin  the public inputs W[1..nbPublic], 32 bytes each, big-endian, canonical
//	            (fr.Bytes is 32 on both curves)
//	proof.bin   a gnark proof of the same witness, Proof.WriteRawTo
//	circuit.r1cs the compiled circuit, cs.WriteTo
//
// r1cs writes just circuit.r1cs, which compiling makes the same for every setup.
//
// verify reads a verifying key written by VerifyingKey.WriteTo or WriteRawTo, a proof
// written by Proof.WriteRawTo or WriteTo, the public inputs in the public.bin layout above
// or as gnark's own public witness (witness.MarshalBinary, told apart by its 12-byte
// header), and exits 0 only when groth16.Verify accepts.
package main

import (
	"bufio"
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"
	"math/big"
	"os"
	"path/filepath"

	"github.com/consensys/gnark-crypto/ecc"
	frbls12381 "github.com/consensys/gnark-crypto/ecc/bls12-381/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/utils/unsafe"
	"github.com/consensys/gnark/backend/groth16"
	groth16bls12381 "github.com/consensys/gnark/backend/groth16/bls12-381"
	groth16bn254 "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
	csbls12381 "github.com/consensys/gnark/constraint/bls12-381"
	cs "github.com/consensys/gnark/constraint/bn254"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

// rounds is the length of the squaring chain. Two constraints a round plus the 64-bit
// decomposition puts the circuit at 2,071 constraints, so the domain is 4096 and the
// prover has to pad A.w and B.w.
const rounds = 1000

// toy has four public inputs and no api.Commit. The bit decomposition gives wires that
// appear only in C, so pk.G1.A and pk.G1.B both drop points at infinity.
type toy struct {
	X   frontend.Variable `gnark:",public"`
	Y   frontend.Variable `gnark:",public"`
	Sum frontend.Variable `gnark:",public"`
	Low frontend.Variable `gnark:",public"`
	S   [rounds]frontend.Variable
}

func (c *toy) Define(api frontend.API) error {
	acc := c.X
	var sum frontend.Variable = 0
	for i := range c.S {
		acc = api.Mul(acc, acc)
		acc = api.Add(acc, api.Mul(c.S[i], c.X))
		sum = api.Add(sum, c.S[i])
	}
	api.AssertIsEqual(acc, c.Y)
	api.AssertIsEqual(sum, c.Sum)
	bits := api.ToBinary(c.S[0], 64)
	api.AssertIsEqual(api.FromBinary(bits[:16]...), c.Low)
	return nil
}

// assignment is the witness over the scalar field of modulus r: S[i] = 3i + 7, X = 5, and
// Y, Sum and Low computed here.
func assignment(r *big.Int) *toy {
	var a toy
	x := big.NewInt(5)
	acc := new(big.Int).Set(x)
	sum := new(big.Int)
	for i := range a.S {
		s := big.NewInt(int64(3*i + 7))
		a.S[i] = s
		t := new(big.Int).Mul(s, x)
		acc.Mul(acc, acc).Add(acc, t).Mod(acc, r)
		sum.Add(sum, s).Mod(sum, r)
	}
	a.X = x
	a.Y = acc
	a.Sum = sum
	a.Low = 7 & 0xffff
	return &a
}

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "gnark-fixture:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	flags := flag.NewFlagSet("gnark-fixture", flag.ContinueOnError)
	name := flags.String("curve", "bn254", "bn254 or bls12-381")
	if err := flags.Parse(args); err != nil {
		return err
	}
	var curve ecc.ID
	switch *name {
	case "bn254":
		curve = ecc.BN254
	case "bls12-381", "bls12_381", "bls12381":
		curve = ecc.BLS12_381
	default:
		return fmt.Errorf("curve %q is neither bn254 nor bls12-381", *name)
	}
	args = flags.Args()
	switch {
	case len(args) == 2 && args[0] == "gen":
		return gen(curve, args[1])
	case len(args) == 2 && args[0] == "r1cs":
		ccs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &toy{})
		if err != nil {
			return fmt.Errorf("compile: %w", err)
		}
		var buf bytes.Buffer
		if _, err := ccs.WriteTo(&buf); err != nil {
			return err
		}
		return os.WriteFile(args[1], buf.Bytes(), 0o644)
	case len(args) == 4 && args[0] == "verify":
		return verify(curve, args[1], args[2], args[3])
	default:
		return errors.New("usage: [-curve bn254|bls12-381] gen <dir> | r1cs <circuit.r1cs> | verify <vk.bin> <public.bin> <proof.bin>")
	}
}

// fixture is what gen writes that only the curve's own packages can write.
type fixture struct {
	dump        func(io.Writer) error
	solution    func(io.Writer) error
	public      func(io.Writer)
	rawProof    func(io.Writer) error
	constraints int
	wires       int
	nbPublic    int
	domain      uint64
}

func bn254Fixture(ccs constraint.ConstraintSystem, full witness.Witness, pk groth16.ProvingKey, proof groth16.Proof) (*fixture, error) {
	r1, ok := ccs.(*cs.R1CS)
	if !ok {
		return nil, errors.New("not a BN254 R1CS")
	}
	raw, err := r1.Solve(full)
	if err != nil {
		return nil, fmt.Errorf("solve: %w", err)
	}
	sol := raw.(*cs.R1CSSolution)
	if len(sol.A) != r1.GetNbConstraints() || len(sol.B) != r1.GetNbConstraints() {
		return nil, fmt.Errorf("solution has %d and %d rows for %d constraints", len(sol.A), len(sol.B), r1.GetNbConstraints())
	}
	nbPublic := r1.GetNbPublicVariables()
	return &fixture{
		dump: pk.(*groth16bn254.ProvingKey).WriteDump,
		solution: func(w io.Writer) error {
			if err := unsafe.WriteMarker(w); err != nil {
				return err
			}
			for _, v := range []fr.Vector{sol.W, sol.A, sol.B} {
				if err := unsafe.WriteSlice(w, []fr.Element(v)); err != nil {
					return err
				}
			}
			return nil
		},
		public: func(w io.Writer) {
			for i := 1; i < nbPublic; i++ {
				b := sol.W[i].Bytes()
				w.Write(b[:])
			}
		},
		rawProof: func(w io.Writer) error {
			_, err := proof.(*groth16bn254.Proof).WriteRawTo(w)
			return err
		},
		constraints: r1.GetNbConstraints(),
		wires:       len(sol.W),
		nbPublic:    nbPublic,
		domain:      pk.(*groth16bn254.ProvingKey).Domain.Cardinality,
	}, nil
}

func bls12381Fixture(ccs constraint.ConstraintSystem, full witness.Witness, pk groth16.ProvingKey, proof groth16.Proof) (*fixture, error) {
	r1, ok := ccs.(*csbls12381.R1CS)
	if !ok {
		return nil, errors.New("not a BLS12-381 R1CS")
	}
	raw, err := r1.Solve(full)
	if err != nil {
		return nil, fmt.Errorf("solve: %w", err)
	}
	sol := raw.(*csbls12381.R1CSSolution)
	if len(sol.A) != r1.GetNbConstraints() || len(sol.B) != r1.GetNbConstraints() {
		return nil, fmt.Errorf("solution has %d and %d rows for %d constraints", len(sol.A), len(sol.B), r1.GetNbConstraints())
	}
	nbPublic := r1.GetNbPublicVariables()
	return &fixture{
		dump: pk.(*groth16bls12381.ProvingKey).WriteDump,
		solution: func(w io.Writer) error {
			if err := unsafe.WriteMarker(w); err != nil {
				return err
			}
			for _, v := range []frbls12381.Vector{sol.W, sol.A, sol.B} {
				if err := unsafe.WriteSlice(w, []frbls12381.Element(v)); err != nil {
					return err
				}
			}
			return nil
		},
		public: func(w io.Writer) {
			for i := 1; i < nbPublic; i++ {
				b := sol.W[i].Bytes()
				w.Write(b[:])
			}
		},
		rawProof: func(w io.Writer) error {
			_, err := proof.(*groth16bls12381.Proof).WriteRawTo(w)
			return err
		},
		constraints: r1.GetNbConstraints(),
		wires:       len(sol.W),
		nbPublic:    nbPublic,
		domain:      pk.(*groth16bls12381.ProvingKey).Domain.Cardinality,
	}, nil
}

func gen(curve ecc.ID, dir string) error {
	ccs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &toy{})
	if err != nil {
		return fmt.Errorf("compile: %w", err)
	}
	pk, vk, err := groth16.Setup(ccs)
	if err != nil {
		return fmt.Errorf("setup: %w", err)
	}
	full, err := frontend.NewWitness(assignment(curve.ScalarField()), curve.ScalarField())
	if err != nil {
		return fmt.Errorf("witness: %w", err)
	}
	public, err := full.Public()
	if err != nil {
		return err
	}
	proof, err := groth16.Prove(ccs, pk, full)
	if err != nil {
		return fmt.Errorf("prove: %w", err)
	}
	if err := groth16.Verify(proof, vk, public); err != nil {
		return fmt.Errorf("gnark does not verify its own proof: %w", err)
	}
	var f *fixture
	switch curve {
	case ecc.BN254:
		f, err = bn254Fixture(ccs, full, pk, proof)
	case ecc.BLS12_381:
		f, err = bls12381Fixture(ccs, full, pk, proof)
	}
	if err != nil {
		return err
	}

	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	var buf bytes.Buffer
	if err := f.dump(&buf); err != nil {
		return err
	}
	if err := write(dir, "pk.dump", buf.Bytes()); err != nil {
		return err
	}
	buf.Reset()
	if _, err := vk.WriteTo(&buf); err != nil {
		return err
	}
	if err := write(dir, "vk.bin", buf.Bytes()); err != nil {
		return err
	}
	buf.Reset()
	if err := f.solution(&buf); err != nil {
		return err
	}
	if err := write(dir, "witness.bin", buf.Bytes()); err != nil {
		return err
	}
	buf.Reset()
	f.public(&buf)
	if err := write(dir, "public.bin", buf.Bytes()); err != nil {
		return err
	}
	buf.Reset()
	if err := f.rawProof(&buf); err != nil {
		return err
	}
	if err := write(dir, "proof.bin", buf.Bytes()); err != nil {
		return err
	}
	buf.Reset()
	if _, err := ccs.WriteTo(&buf); err != nil {
		return err
	}
	if err := write(dir, "circuit.r1cs", buf.Bytes()); err != nil {
		return err
	}
	fmt.Printf("constraints %d, wires %d, public %d (with the constant wire), domain %d\n",
		f.constraints, f.wires, f.nbPublic, f.domain)
	return nil
}

func verify(curve ecc.ID, vkPath, publicPath, proofPath string) error {
	vk := groth16.NewVerifyingKey(curve)
	if err := readFrom(vkPath, vk); err != nil {
		return fmt.Errorf("read vk: %w", err)
	}
	proof := groth16.NewProof(curve)
	if err := readFrom(proofPath, proof); err != nil {
		return fmt.Errorf("read proof: %w", err)
	}
	raw, err := os.ReadFile(publicPath)
	if err != nil {
		return err
	}
	// A public witness is a 12-byte header and whole scalars, so never a multiple of 32.
	if len(raw)%fr.Bytes == 12 {
		public, err := witness.New(curve.ScalarField())
		if err != nil {
			return err
		}
		if err := public.UnmarshalBinary(raw); err != nil {
			return fmt.Errorf("public witness: %w", err)
		}
		if err := groth16.Verify(proof, vk, public); err != nil {
			return fmt.Errorf("groth16.Verify: %w", err)
		}
		fmt.Println("ok")
		return nil
	}
	if len(raw)%fr.Bytes != 0 {
		return fmt.Errorf("public inputs are %d bytes, not a multiple of %d", len(raw), fr.Bytes)
	}
	n := len(raw) / fr.Bytes
	r := curve.ScalarField()
	values := make(chan any, n)
	for i := 0; i < n; i++ {
		// SetBytesCanonical's refusal, for either field.
		e := new(big.Int).SetBytes(raw[i*fr.Bytes : (i+1)*fr.Bytes])
		if e.Cmp(r) >= 0 {
			return fmt.Errorf("public input %d: not below the scalar modulus", i)
		}
		values <- e
	}
	close(values)
	public, err := witness.New(r)
	if err != nil {
		return err
	}
	if err := public.Fill(n, 0, values); err != nil {
		return err
	}
	if err := groth16.Verify(proof, vk, public); err != nil {
		return fmt.Errorf("groth16.Verify: %w", err)
	}
	fmt.Println("ok")
	return nil
}

func readFrom(path string, into io.ReaderFrom) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = into.ReadFrom(bufio.NewReader(f))
	return err
}

func write(dir, name string, b []byte) error {
	return os.WriteFile(filepath.Join(dir, name), b, 0o644)
}
