#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| snarkrs_fuzz::json_public(data));
