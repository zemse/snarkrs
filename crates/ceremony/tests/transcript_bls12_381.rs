//! Byte vectors for [`snarkrs_ceremony::transcript`] on BLS12-381, printed by snarkjs
//! 0.7.6 with ffjavascript 0.3.1 over `buildBls12381`, the way `tests/transcript.rs` pins
//! BN254's. What differs from BN254 is exactly what these pin: `fromRng` masks to 255 bits
//! for `Fr` and 381 for `Fq` over six limbs, `G1.fromRng` multiplies by `cofactorG1` and
//! `G2.fromRng` by the whole 508-bit `cofactorG2`, and every encoding is 48 bytes a
//! coordinate.
//!
//! The script, in outline (`tv-bls.mjs`, run from the npx cache's `node_modules`):
//!
//! ```js
//! import { ChaCha, buildBls12381 } from "ffjavascript";
//! import { sha256 } from "@noble/hashes/sha256";
//! import { createPTauKey, hashToG2 } from "snarkjs/src/keypair.js";
//! import { toPtauPubKeyRpr } from "snarkjs/src/powersoftau_utils.js";
//! const curve = await buildBls12381(true);
//! let rng = new ChaCha([1,2,3,4,5,6,7,8]);
//! curve.Fr.fromRng(rng); curve.Fr.fromRng(rng); curve.F1.fromRng(rng); rng.nextU32();
//! rng = new ChaCha([1,2,3,4,5,6,7,8]);
//! curve.G1.toUncompressed(curve.G1.toAffine(curve.G1.fromRng(rng))); rng.nextU32();
//! curve.G2.toUncompressed(curve.G2.toAffine(curve.G2.fromRng(rng))); rng.nextU32();
//! hashToG2(curve, [0, 1, .., 63]);
//! // the beacon key: 1024 rounds of SHA-256 over 0a0b0c0d, challenge [255, 254, .., 192]
//! toPtauPubKeyRpr(buff, 0, curve, createPTauKey(curve, challenge, rng), false);
//! G.toRprCompressed(buff, 0, G.toAffine(+-G.g));
//! ```

use sha2::{Digest as _, Sha256};
use snarkrs_ceremony::transcript::*;
use snarkrs_field::bls12_381::{Bls12_381, G1Affine, G2Affine};
use snarkrs_field::{AffineRepr, BigInteger};

type C = Bls12_381;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn g1_u(p: &G1Affine) -> String {
    let mut out = vec![0u8; 96];
    g1_uncompressed_into::<C>(p, &mut out);
    hex(&out)
}

fn g2_u(p: &G2Affine) -> String {
    let mut out = vec![0u8; 192];
    g2_uncompressed_into::<C>(p, &mut out);
    hex(&out)
}

const SEED_1_8: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

/// `Fr.fromRng` twice then `Fq.fromRng`, as the raw Montgomery buffers, then the next word:
/// the 255-bit and 381-bit masks, and the six-limb draw of `Fq`.
#[test]
fn field_draws_match_ffjavascript() {
    let mut rng = CeremonyRng::from_seed_words(SEED_1_8);
    let fr = fr_from_rng_of::<C>(&mut rng);
    assert_eq!(
        hex(&fr.0.to_bytes_le()),
        "60fdd7a10d129188d8ca96f8d9156a549da4f57c14699712c15bb5af6e37c21e"
    );
    let fr2 = fr_from_rng_of::<C>(&mut rng);
    assert_eq!(
        hex(&fr2.0.to_bytes_le()),
        "06b162f2df27ce4597bc554f50fe4b5f9c341f8fad15d5fe3b86576c0e540e6d"
    );
    let fq = fq_from_rng_of::<C>(&mut rng);
    assert_eq!(
        hex(&fq.0.to_bytes_le()),
        concat!(
        "3a997b987db88cee5ac573d2846c8d8876f449c4fb4a0a0570f59ba4dc0053f891a267435fbde2dc68c1f0f3",
        "361a390b",
    )
    );
    assert_eq!(rng.next_u32(), 3001009253);
}

/// `G1.fromRng` then `G2.fromRng` on one stream, both cleared by ffjavascript's literal
/// cofactors, and the word after each.
#[test]
fn group_draws_clear_the_cofactors_as_ffjavascript_does() {
    let mut rng = CeremonyRng::from_seed_words(SEED_1_8);
    let g1 = g1_from_rng_of::<C>(&mut rng);
    assert!(g1.is_in_correct_subgroup_assuming_on_curve());
    assert_eq!(
        g1_u(&g1),
        concat!(
        "0d7f9ce4243c4dcc3a3ae5459e45393816c22b709c4a6066a29638edacb0e8d17a2fd9a2f680f5a9a6a4e0e6",
        "9aec7aa80a558441b6ab02a1b15e0ab2cacb812f1d7e714f3e05c9bd9c0ccc87bd99e9a53bacfe2b75931f1d",
        "d8c2511c31f7410f",
    )
    );
    assert_eq!(rng.next_u32(), 1130865297);
    let g2 = g2_from_rng_of::<C>(&mut rng);
    assert!(g2.is_in_correct_subgroup_assuming_on_curve());
    assert_eq!(
        g2_u(&g2),
        concat!(
        "0ef617cf80b390b67d10129c0739cf23fcdf5995cabf216423a3ad8502ef6b447e01cc07d8bc2fd177fda7c0",
        "5c1c1c3018e5c83c46410898a0e231202930748966bcc2e3cbec186d8b5fe280718e4014682e57a248abb709",
        "a2c159df69f3c83114c84210e7fa6e23a938ee9bdad227c7abd00a0185bf1c78d623cd0d07ffa76bcf8961f2",
        "1d21ae1a2cffba7aec7d3f1f097dd344c899915b333d792b67b0bb2f8783628e2493abb9a83c3f9fc583db23",
        "28e334392343b4c66aaf4367834c0dd3",
    )
    );
    assert_eq!(rng.next_u32(), 406689198);
}

#[test]
fn hash_to_g2_matches_snarkjs() {
    let mut digest = [0u8; 64];
    for (i, b) in digest.iter_mut().enumerate() {
        *b = i as u8;
    }
    assert_eq!(
        g2_u(&hash_to_g2_of::<C>(&digest)),
        concat!(
        "161619e314602b565dabfe1a1729c229bf45bf29977f99ab88403e1ccf27793bc64d0d852853e7d5d4be7f0c",
        "d32dc95e037ff5781e576ab4707b78997770b29a433b65f13f2976bd29dea388175d4f602d048fd5e3802d30",
        "9047278bfd6499d60466c63eee161adff05a6ef277f95a9dd3377d505756632eb4310be7f05a043ed2fdb546",
        "2abca9cb5db9dbcb7fc88e58166db2c612d1b033e16cdd2b90e37eccc463908b623ee8da47907a6c1ebcddad",
        "50b1c807265fa76d52139f5296feb9a5",
    )
    );
}

/// `createPTauKey` from a beacon's RNG: three scalars, three `g1_s`, three `getG2sp`, and
/// the 1152-byte uncompressed pubkey blob the response hash absorbs.
#[test]
fn beacon_ptau_key_matches_snarkjs() {
    let mut cur = vec![0x0a, 0x0b, 0x0c, 0x0d];
    for _ in 0..1024 {
        cur = Sha256::digest(&cur).to_vec();
    }
    let mut words = [0u32; 8];
    for (i, w) in words.iter_mut().enumerate() {
        *w = u32::from_be_bytes(cur[i * 4..i * 4 + 4].try_into().unwrap());
    }
    let mut rng = CeremonyRng::from_seed_words(words);
    let mut challenge = [0u8; 64];
    for (i, b) in challenge.iter_mut().enumerate() {
        *b = 255 - i as u8;
    }
    let key = create_ptau_key_of::<C>(&mut rng, &challenge);
    for (got, want) in [&key.tau, &key.alpha, &key.beta].iter().zip([
        "42ef4b6b13fed6bbada810fce61ec502cb63c159875cd510741f9b21930fcd05",
        "6e217c68838683cd552195489e616112af3ebd5217f37ab08863669cfc25094e",
        "f5ec0833ff058baecdf8c2a46cf1eba10d38ee14d0e3a0750167782c7d5f8e2f",
    ]) {
        assert_eq!(hex(&got.prv_key.expose().0.to_bytes_le()), want);
    }
    let blob = write_ptau_pubkey_of::<C>(&key.pubkeys(), false);
    assert_eq!(blob.len(), ptau_pubkey_bytes::<C>());
    assert_eq!(
        hex(&blob),
        concat!(
        "15ff27597d2f8c1c2e01216d5fd78bc25ab42adace1575798b086b9bb0e4542bf62e8deda0193e7af4a2517c",
        "2a56aad5193eb510ac7c93821e4c934c14110782ed1c1eadfe095a0b108aaaab7f58ef84bd497839511cdb2a",
        "54ccf240513dad1606e53a9e78e58956a2a85fda8673f930f2115a3746244c6967c591fffabda5faeca029b6",
        "e07ffa7565667962b078d06a118ad8dc726875267cb4cfd0b20e8730414b05bdd42cef96fe7fef07778bc463",
        "3337908e4198314056547c215de0e6551097dca4f8901a7d6f410838cd38638905cd0bddf3d38b2fc3c10076",
        "839102ad998cb20581a119e484b1a3e601ee55ce047ab09236f3ecb0c2bd0b96fffd4690970ca32570fb885e",
        "1fed02e91314bfd1ff801940fcf6373ab2b74dd3bc6eb19f0f9e4a856a896ce4174ff0ea0e2f4e60f7f15501",
        "a58a347ebf8c6aebcc26b8c97afba65b8ff7d114289dc1b1c2e49a200665037621c537bf3cc50f1cb4524e60",
        "96bc9c2eac7a80577adbcf3b34e5280649f272f679a27556d98f866e305e640413c6a65fdc97404e367253b9",
        "67c5d389d0f96dcac778db1178965088111ce759c40f570b1c09a40609446b631b030c7c0951e7b069174c4b",
        "db30408ad14ad7146be0d5de54d3fc4a569a9efd6eb815188985ae4305e4d98ab4fa690801aaa5a50f9dbb51",
        "bb1721b71a170967e41be54b64663b7b2e7180c3c5efa5743b94fc8e1dac728208e04684c1bd6877024e2ce4",
        "0f79814000b6beb5638f236ce0d151a4784fc50c6a8ca176761f71f878f4b20b1afb9280655012ef6d8cb78a",
        "1cd9750815cd2e93102150bf58734c6704b4aa29b35def34ebadab768d0099600a4b69a72c312b348de87d2d",
        "cb8b37355512747a051c047833d23344907f808d2901c725b879e1b10c732dd9b9e1002050ef90cea8a8c030",
        "171683abcb22fcb0c7362e1e176084ebb7bb3bca531071b1edac75de01ea6675066b3e3d21b81240956291b4",
        "d7135d771125ee2c48c53540cac6cefa0847beeeaef5f724eec6b5d320ea0ddbe09db9ed4973120b0edd0bf9",
        "6e9a963190887d9157a605ecaefa94ad3678f41313bf12caf753c55491c626900eaca904e05094a99c129b74",
        "ec32762d2bb5db5288aec83c9d6d5bec2a54bde34d94b8d50e65d0f300f24c99d5d791ac0d0a5f1db48b7532",
        "5e336db0c6a0a8af1a4d323ebd939970481ae351b659965db9ad804101c245a3a25f4249589248dd05265156",
        "ff1ec19bac012295e43bc7a847b22fa88df6e590ac57305f2d04dffd1564674b199ea1d9271e646db250265b",
        "cf94f583f7b1691aa9d03acbe953630cd987776d4afd67314039b88ee6389f81296092ee18de019c7d2995c0",
        "608065d408bf95ce6aa2ab754c304be3dfd31caf72fb755a573c0e99ce1f8105b744b0c04ddc45b8135ee0b1",
        "e0ffeb4807de6b3ac439670ec1c8a4688f9e4560875fe70da32e6910431ff838cc0d5f5033b5e78f15b25da6",
        "0efbc42105a31e2b68c612ec19ab2dec07501a6dc4b37336856eeab92fe8906fa00dc8b06cc9cacf9c796aea",
        "fa826bb906f64275887e0348338150930919941cf01b4a43711b0fdd6befd9eed8b50e0a2d12d06b319c8022",
        "f0d49ca18b96d460",
    )
    );
    assert_eq!(rng.next_u32(), 1355002004);
}

/// The generator and its negation compressed, which pins the 48- and 96-byte forms and
/// the sign flag, and their round trip.
#[test]
fn compressed_generators_match_snarkjs() {
    let mut out = vec![0u8; 96];
    for (p, want) in [
        (G1Affine::generator(), "17f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb"),
        (-G1Affine::generator(), "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb"),
    ] {
        g1_compressed_into::<C>(&p, &mut out[..48]);
        assert_eq!(hex(&out[..48]), want);
        assert_eq!(g1_from_compressed_of::<C>(&out[..48]).unwrap(), p);
    }
    for (p, want) in [
        (
            G2Affine::generator(),
            concat!(
                "13e02b6052719f607dacd3a088274f65596bd0d09920b61ab5da61bbdc7f5049334cf11213945d57e5ac7d05",
                "5d042b7e024aa2b2f08f0a91260805272dc51051c6e47ad4fa403b02b4510b647ae3d1770bac0326a805bbef",
                "d48056c8c121bdb8",
            ),
        ),
        (
            -G2Affine::generator(),
            concat!(
                "93e02b6052719f607dacd3a088274f65596bd0d09920b61ab5da61bbdc7f5049334cf11213945d57e5ac7d05",
                "5d042b7e024aa2b2f08f0a91260805272dc51051c6e47ad4fa403b02b4510b647ae3d1770bac0326a805bbef",
                "d48056c8c121bdb8",
            ),
        ),
    ] {
        g2_compressed_into::<C>(&p, &mut out);
        assert_eq!(hex(&out), want);
        assert_eq!(g2_from_compressed_of::<C>(&out).unwrap(), p);
    }
}
