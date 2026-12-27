//! snarkjs' command line, rewritten into one clap can parse.
//!
//! snarkjs 0.8.1 does not parse its command line the way clap does (`src/clprocessor.js`),
//! and a drop-in has to accept every line snarkjs accepts:
//!
//! - Every token that starts with `-` is an option, wherever it is on the line. Leading
//!   dashes are stripped however many there are, and `key=value` splits at the first `=`.
//!   Anything else is a word.
//! - The leading words name the command, compared case-insensitively against the full
//!   command and each of its aliases, and the words after them are positional parameters.
//!   The first command in table order with a matching alias wins.
//! - Options have short forms (`-v`, `-e`, `-n`) that the long names stand for.
//!
//! [`normalise`] does that part and hands clap a line in its own dialect: the canonical
//! lower-case command words, the positionals, then every option as `--key` or
//! `--key=value`. Defaults, help and the count of positionals are clap's from there on.
//!
//! Our own options (`--backend`, `--self-verify`, ...) predate this and take their value
//! as the next token, which snarkjs' tokenizer would read as a positional. [`VALUE_OPTIONS`]
//! is the list of those, and `-backend=metal` works as well.

use std::ffi::OsString;

/// Whether snarkrs runs a snarkjs command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Support {
    Yes,
    /// A different proving system. snarkrs is Groth16 only.
    Never,
}

/// One entry of snarkjs' `commands` table (`cli.js:55-366`).
#[derive(Debug, PartialEq, Eq)]
pub struct Command {
    /// The usage line exactly as snarkjs writes it: command words, then `<required>` and
    /// `[optional]` parameters.
    pub cmd: &'static str,
    pub alias: &'static [&'static str],
    pub support: Support,
}

impl Command {
    /// The command words, the part of `cmd` before the first parameter.
    pub fn words(&self) -> Vec<&'static str> {
        command_words(self.cmd)
    }

    /// The short alias the help shows beside the command, such as `g16p`: the first one.
    pub fn shortcut(&self) -> Option<String> {
        self.alias.first().map(|a| command_words(a).join(" "))
    }

    /// The parameter half of `cmd`, as the usage line prints it.
    pub fn params(&self) -> String {
        let n = self.words().len();
        self.cmd
            .split_whitespace()
            .skip(n)
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Every word sequence that selects this command, its own first.
    fn spellings(&self) -> Vec<Vec<&'static str>> {
        std::iter::once(self.cmd)
            .chain(self.alias.iter().copied())
            .map(command_words)
            .collect()
    }
}

/// `parseLine` in `clprocessor.js`: words up to the first one that opens with `<`, `[` or
/// `-`. The legacy aliases carry option specs such as `verify -vk|verificationkey`, and this
/// is what drops them: snarkjs never reads those options, only the words in front.
fn command_words(line: &'static str) -> Vec<&'static str> {
    line.split_whitespace()
        .take_while(|w| !w.starts_with(['<', '[', '-']))
        .collect()
}

use Support::*;

/// snarkjs 0.8.1's table, in its order, with its aliases verbatim.
///
/// The one place this does not reproduce snarkjs is `zkey verify`, where 0.8.1 rejects both
/// of its own documented spellings with exit 99. `zkey verify` is an alias of the r1cs
/// form, snarkjs matches all of a command's aliases in lockstep and takes the first to run
/// out, and that is the two-word alias: `zkey verify r1cs a b c` becomes four parameters
/// with "r1cs" first, and `zkey verify init a b c` is matched by the r1cs command before
/// the init one is tried. Only `zkv`, `zkvr`, `zkvi` and the bare `zkey verify` work there.
/// Here [`find`] takes the longest matching spelling and the init form comes first, so
/// both documented lines work and every line that worked in snarkjs means the same thing.
pub const COMMANDS: &[Command] = &[
    Command {
        cmd: "powersoftau new <curve> <power> [powersoftau_0000.ptau]",
        alias: &["ptn"],
        support: Yes,
    },
    Command {
        cmd: "powersoftau contribute <powersoftau.ptau> <new_powersoftau.ptau>",
        alias: &["ptc"],
        support: Yes,
    },
    Command {
        cmd: "powersoftau export challenge <powersoftau_0000.ptau> [challenge]",
        alias: &["ptec"],
        support: Yes,
    },
    Command {
        cmd: "powersoftau challenge contribute <curve> <challenge> [response]",
        alias: &["ptcc"],
        support: Yes,
    },
    Command {
        cmd: "powersoftau import response <powersoftau_old.ptau> <response> <<powersoftau_new.ptau>",
        alias: &["ptir"],
        support: Yes,
    },
    Command {
        cmd: "powersoftau beacon <old_powersoftau.ptau> <new_powersoftau.ptau> <beaconHash(Hex)> <numIterationsExp>",
        alias: &["ptb"],
        support: Yes,
    },
    Command {
        cmd: "powersoftau prepare phase2 <powersoftau.ptau> <new_powersoftau.ptau>",
        alias: &["pt2"],
        support: Yes,
    },
    Command {
        cmd: "powersoftau convert <old_powersoftau.ptau> <new_powersoftau.ptau>",
        alias: &["ptcv"],
        support: Yes,
    },
    Command {
        cmd: "powersoftau truncate <powersoftau.ptau>",
        alias: &["ptt"],
        support: Yes,
    },
    Command {
        cmd: "powersoftau verify <powersoftau.ptau>",
        alias: &["ptv"],
        support: Yes,
    },
    Command {
        cmd: "powersoftau export json <powersoftau_0000.ptau> <powersoftau_0000.json>",
        alias: &["ptej"],
        support: Yes,
    },
    Command {
        cmd: "r1cs info [circuit.r1cs]",
        alias: &["ri", "info -r|r1cs:circuit.r1cs"],
        support: Yes,
    },
    Command {
        cmd: "r1cs print [circuit.r1cs] [circuit.sym]",
        alias: &["rp", "print -r|r1cs:circuit.r1cs -s|sym"],
        support: Yes,
    },
    Command {
        cmd: "r1cs export json [circuit.r1cs] [circuit.json]",
        alias: &["rej"],
        support: Yes,
    },
    Command {
        cmd: "wtns calculate [circuit.wasm] [input.json] [witness.wtns]",
        alias: &[
            "wc",
            "calculatewitness -ws|wasm:circuit.wasm -i|input:input.json -wt|witness:witness.wtns",
        ],
        support: Yes,
    },
    Command {
        cmd: "wtns debug [circuit.wasm] [input.json] [witness.wtns] [circuit.sym]",
        alias: &["wd"],
        support: Yes,
    },
    Command {
        cmd: "wtns export json [witness.wtns] [witness.json]",
        alias: &["wej"],
        support: Yes,
    },
    Command {
        cmd: "wtns check [circuit.r1cs] [[witness.wtns]",
        alias: &["wchk"],
        support: Yes,
    },
    Command {
        cmd: "zkey contribute <circuit_old.zkey> <circuit_new.zkey>",
        alias: &["zkc"],
        support: Yes,
    },
    Command {
        cmd: "zkey export bellman <circuit_xxxx.zkey> [circuit.mpcparams]",
        alias: &["zkeb"],
        support: Yes,
    },
    Command {
        cmd: "zkey bellman contribute <curve> <circuit.mpcparams> <circuit_response.mpcparams>",
        alias: &["zkbc"],
        support: Yes,
    },
    Command {
        cmd: "zkey import bellman <circuit_old.zkey> <circuit.mpcparams> <circuit_new.zkey>",
        alias: &["zkib"],
        support: Yes,
    },
    Command {
        cmd: "zkey beacon <circuit_old.zkey> <circuit_new.zkey> <beaconHash(Hex)> <numIterationsExp>",
        alias: &["zkb"],
        support: Yes,
    },
    Command {
        cmd: "zkey verify init [circuit_0000.zkey] [powersoftau.ptau] [circuit_final.zkey]",
        alias: &["zkvi"],
        support: Yes,
    },
    Command {
        cmd: "zkey verify r1cs [circuit.r1cs] [powersoftau.ptau] [circuit_final.zkey]",
        alias: &["zkv", "zkvr", "zkey verify"],
        support: Yes,
    },
    Command {
        cmd: "zkey export verificationkey [circuit_final.zkey] [verification_key.json]",
        alias: &["zkev"],
        support: Yes,
    },
    Command {
        cmd: "zkey export json [circuit_final.zkey] [circuit_final.zkey.json]",
        alias: &["zkej"],
        support: Yes,
    },
    Command {
        cmd: "zkey export solidityverifier [circuit_final.zkey] [verifier.sol]",
        alias: &["zkesv", "generateverifier -vk|verificationkey -v|verifier"],
        support: Yes,
    },
    Command {
        cmd: "zkey export soliditycalldata [public.json] [proof.json]",
        alias: &["zkesc", "generatecall -pub|public -p|proof"],
        support: Yes,
    },
    Command {
        cmd: "groth16 setup [circuit.r1cs] [powersoftau.ptau] [circuit_0000.zkey]",
        alias: &["g16s", "zkn", "zkey new"],
        support: Yes,
    },
    Command {
        cmd: "groth16 prove [circuit_final.zkey] [witness.wtns] [proof.json] [public.json]",
        alias: &[
            "g16p",
            "zpw",
            "zksnark proof",
            "proof -pk|provingkey -wt|witness -p|proof -pub|public",
        ],
        support: Yes,
    },
    Command {
        cmd: "groth16 fullprove [input.json] [circuit_final.wasm] [circuit_final.zkey] [proof.json] [public.json]",
        alias: &["g16f", "g16i"],
        support: Yes,
    },
    Command {
        cmd: "groth16 verify [verification_key.json] [public.json] [proof.json]",
        alias: &["g16v", "verify -vk|verificationkey -pub|public -p|proof"],
        support: Yes,
    },
    Command {
        cmd: "plonk setup [circuit.r1cs] [powersoftau.ptau] [circuit.zkey]",
        alias: &["pks"],
        support: Never,
    },
    Command {
        cmd: "plonk prove [circuit.zkey] [witness.wtns] [proof.json] [public.json]",
        alias: &["pkp"],
        support: Never,
    },
    Command {
        cmd: "plonk fullprove [input.json] [circuit.wasm] [circuit.zkey] [proof.json] [public.json]",
        alias: &["pkf"],
        support: Never,
    },
    Command {
        cmd: "plonk verify [verification_key.json] [public.json] [proof.json]",
        alias: &["pkv"],
        support: Never,
    },
    Command {
        cmd: "fflonk setup [circuit.r1cs] [powersoftau.ptau] [circuit.zkey]",
        alias: &["ffs"],
        support: Never,
    },
    Command {
        cmd: "fflonk prove [circuit.zkey] [witness.wtns] [proof.json] [public.json]",
        alias: &["ffp"],
        support: Never,
    },
    Command {
        cmd: "fflonk fullprove [witness.json] [circuit.wasm] [circuit.zkey] [proof.json] [public.json]",
        alias: &["fff"],
        support: Never,
    },
    Command {
        cmd: "fflonk verify [verification_key.json] [public.json] [proof.json]",
        alias: &["ffv"],
        support: Never,
    },
    Command {
        cmd: "file info [binary.file]",
        alias: &["fi"],
        support: Yes,
    },
];

/// Commands of ours that snarkjs does not have. They keep clap's own syntax and are passed
/// through untouched.
pub const EXTRAS: &[&str] = &[
    "bench",
    "speed",
    "gnark",
    "trace",
    #[cfg(feature = "cuda")]
    "fft-bench",
];

/// Our options that take their value as the next token. Everything else is a flag or
/// `key=value`, as in snarkjs.
pub const VALUE_OPTIONS: &[&str] = &[
    "backend",
    "self-verify",
    "fallback",
    "vkey",
    "threads",
    "power",
    "check",
    "max-beacon-exp",
    "witness-timeout",
    "expect",
];

/// snarkjs' short option names (`-verbose|v`, `-entropy|e`, `-name|n`, and `wtns debug`'s
/// `-get|g`, `-set|s`, `-trigger|t`) and `-V`. `-h` stays short: it is clap's summary
/// help, where `--help` is the whole of it.
fn long_name(key: &str) -> &str {
    match key {
        "v" => "verbose",
        "e" => "entropy",
        "n" => "name",
        "g" => "get",
        "s" => "set",
        "t" => "trigger",
        "V" => "version",
        other => other,
    }
}

/// What [`normalise`] made of a command line.
#[derive(Debug, PartialEq, Eq)]
pub enum Parsed {
    /// A line for clap.
    Clap(Vec<OsString>),
    /// No command words and no `--help` or `--version`: snarkjs prints its command list
    /// and exits 99.
    NoCommand,
    /// `--help` or `-h` and no command words: the command list, exit 0. `long` for
    /// `--help`, which adds the table of shortcuts.
    Help { long: bool },
    /// Words that name no command, exit 99 as in snarkjs. Lower-cased, for clap to say
    /// which one it stopped at.
    Unknown(Vec<String>),
    /// A snarkjs command snarkrs does not run.
    Unsupported(&'static Command),
}

/// The command a line of words selects, and the words after it. The first command in table
/// order with any matching spelling, and of its spellings the longest; see [`COMMANDS`].
pub fn find(words: &[String]) -> Option<(&'static Command, &[String])> {
    COMMANDS.iter().find_map(|c| {
        c.spellings()
            .into_iter()
            .filter(|s| {
                s.len() <= words.len()
                    && s.iter().zip(words).all(|(a, b)| a.eq_ignore_ascii_case(b))
            })
            .map(|s| s.len())
            .max()
            .map(|n| (c, &words[n..]))
    })
}

/// snarkjs' command line (`argv[0]` included) into clap's. See the module docs.
pub fn normalise(args: impl IntoIterator<Item = OsString>) -> Parsed {
    let args: Vec<OsString> = args.into_iter().collect();
    let Some((prog, rest)) = args.split_first() else {
        return Parsed::NoCommand;
    };
    let rest: Vec<String> = rest
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();

    let mut words = Vec::new();
    let mut options = Vec::new();
    let mut tokens = rest.iter();
    while let Some(tok) = tokens.next() {
        let Some(stripped) = tok.strip_prefix('-') else {
            words.push(tok.clone());
            continue;
        };
        let stripped = stripped.trim_start_matches('-');
        // A bare `-` or `--` has no key. snarkjs files it under "" and never reads it.
        if stripped.is_empty() {
            continue;
        }
        let (key, value) = match stripped.split_once('=') {
            Some((k, v)) => (k, Some(v.to_string())),
            None => (stripped, None),
        };
        let key = long_name(key);
        let value = match value {
            None if VALUE_OPTIONS.contains(&key) => tokens.next().cloned(),
            v => v,
        };
        options.push(match value {
            Some(v) => format!("--{key}={v}"),
            None if key == "h" => "-h".to_string(),
            None => format!("--{key}"),
        });
    }

    if let Some(first) = words.first() {
        if EXTRAS.iter().any(|e| first.eq_ignore_ascii_case(e)) {
            return Parsed::Clap(args);
        }
        // Not snarkjs': `help groth16 prove` is `groth16 prove --help`, as in git and cargo.
        if first.eq_ignore_ascii_case("help") {
            words.remove(0);
            options.push("--help".to_string());
            if let Some(first) = words.first() {
                if EXTRAS.iter().any(|e| first.eq_ignore_ascii_case(e)) {
                    let mut line = vec![prog.clone()];
                    line.extend(words.iter().map(OsString::from));
                    line.push("--help".into());
                    return Parsed::Clap(line);
                }
            }
        }
    }
    let Some((cmd, positionals)) = find(&words) else {
        if words.is_empty() {
            if options.iter().any(|o| o == "--help") {
                return Parsed::Help { long: true };
            }
            if options.iter().any(|o| o == "-h") {
                return Parsed::Help { long: false };
            }
            if options.iter().any(|o| o == "--version") {
                return Parsed::Clap(vec![prog.clone(), "--version".into()]);
            }
            return Parsed::NoCommand;
        }
        let words: Vec<String> = words.iter().map(|w| w.to_ascii_lowercase()).collect();
        // `groth16 --help` is a family's own help, which clap has. A word it does not
        // know is clap's error then, the same as without `--help`.
        if let Some(help) = options.iter().find(|o| *o == "--help" || *o == "-h") {
            let mut line = vec![prog.clone()];
            line.extend(words.iter().map(OsString::from));
            line.push(help.into());
            return Parsed::Clap(line);
        }
        return Parsed::Unknown(words);
    };
    if cmd.support != Yes {
        return Parsed::Unsupported(cmd);
    }
    let mut line = vec![prog.clone()];
    line.extend(cmd.words().into_iter().map(OsString::from));
    line.extend(positionals.iter().map(OsString::from));
    line.extend(options.into_iter().map(OsString::from));
    Parsed::Clap(line)
}

/// The supported commands that have `word` as one of their command words, in full: what
/// `prove` alone might have meant. Empty for a word no command has.
pub fn commands_with_word(word: &str) -> Vec<String> {
    COMMANDS
        .iter()
        .filter(|c| c.support == Yes && c.words().iter().any(|w| w.eq_ignore_ascii_case(word)))
        .map(|c| c.words().join(" "))
        .collect()
}

/// `curves.getCurveFromName`: case and punctuation fold away, so `bn128`, `BN-254` and
/// `alt_bn128` all name BN254, and `bls12381` and `BLS12-381` name BLS12-381.
pub fn check_curve(name: &str) -> anyhow::Result<snarkrs_field::CurveId> {
    snarkrs_field::CurveId::from_snarkjs_name(name)
        .ok_or_else(|| anyhow::anyhow!("Curve not supported: {name}"))
}

/// `changeExt` in cli.js, the default response name of the two challenge contributes: the
/// text up to and including the last `.` anywhere in the name, then `ext`, or the whole name
/// and `.ext` when there is no dot. The dot need not be in the file name, so `./challenge`
/// becomes `.response`, as it does in snarkjs.
pub fn change_ext(name: &str, ext: &str) -> String {
    match name.rfind('.') {
        Some(i) => format!("{}{ext}", &name[..=i]),
        None => format!("{name}.{ext}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn norm(line: &str) -> Parsed {
        normalise(
            std::iter::once("snarkrs")
                .chain(line.split_whitespace())
                .map(OsString::from),
        )
    }

    fn clap(line: &str) -> Vec<String> {
        match norm(line) {
            Parsed::Clap(v) => v[1..]
                .iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect(),
            other => panic!("`{line}` did not normalise: {other:?}"),
        }
    }

    #[test]
    fn every_alias_of_every_supported_command_reaches_its_words() {
        for c in COMMANDS.iter().filter(|c| c.support == Yes) {
            for s in c.spellings() {
                let got = clap(&s.join(" "));
                assert_eq!(got, c.words(), "{s:?}");
            }
        }
    }

    #[test]
    fn short_aliases_expand() {
        for (alias, words) in [
            ("ptn bn128 12", "powersoftau new bn128 12"),
            ("pt2 a b", "powersoftau prepare phase2 a b"),
            ("g16p", "groth16 prove"),
            ("g16s", "groth16 setup"),
            ("zkn", "groth16 setup"),
            ("zkey new", "groth16 setup"),
            ("zpw", "groth16 prove"),
            ("zksnark proof", "groth16 prove"),
            ("proof", "groth16 prove"),
            ("verify v p q", "groth16 verify v p q"),
            ("g16v", "groth16 verify"),
            ("zkv", "zkey verify r1cs"),
            ("zkvr", "zkey verify r1cs"),
            ("zkey verify a b c", "zkey verify r1cs a b c"),
            ("zkvi", "zkey verify init"),
            ("zkey verify init a b c", "zkey verify init a b c"),
            ("zkev", "zkey export verificationkey"),
            ("fi x.ptau", "file info x.ptau"),
            ("ptec a", "powersoftau export challenge a"),
            ("ptcc bn128 c", "powersoftau challenge contribute bn128 c"),
            ("ptir a r b", "powersoftau import response a r b"),
            ("ptt a.ptau", "powersoftau truncate a.ptau"),
            ("zkeb a", "zkey export bellman a"),
            ("zkbc bn128 a b", "zkey bellman contribute bn128 a b"),
            ("zkib a m b", "zkey import bellman a m b"),
            ("zkesv", "zkey export solidityverifier"),
            ("generateverifier", "zkey export solidityverifier"),
            ("wc c.wasm i.json", "wtns calculate c.wasm i.json"),
            ("calculatewitness", "wtns calculate"),
            ("wd", "wtns debug"),
            ("g16f i.json c.wasm", "groth16 fullprove i.json c.wasm"),
            ("g16i", "groth16 fullprove"),
        ] {
            assert_eq!(clap(alias).join(" "), words, "{alias}");
        }
    }

    #[test]
    fn command_words_fold_case_and_positionals_do_not() {
        assert_eq!(
            clap("powersOfTau Prepare PHASE2 In.ptau Out.ptau").join(" "),
            "powersoftau prepare phase2 In.ptau Out.ptau"
        );
        assert_eq!(clap("G16V").join(" "), "groth16 verify");
    }

    #[test]
    fn options_go_anywhere_with_any_number_of_dashes() {
        assert_eq!(
            clap("-v zkc -e=some entropy a.zkey --name=me b.zkey").join(" "),
            "zkey contribute entropy a.zkey b.zkey --verbose --entropy=some --name=me"
        );
        assert_eq!(
            clap("ptc a b ---entropy=x=y -n=first").join(" "),
            "powersoftau contribute a b --entropy=x=y --name=first"
        );
        assert_eq!(clap("g16p -h"), ["groth16", "prove", "-h"]);
        assert_eq!(clap("g16p ---help"), ["groth16", "prove", "--help"]);
        assert_eq!(
            clap("wd -g -set --t").join(" "),
            "wtns debug --get --set --trigger"
        );
    }

    #[test]
    fn our_value_options_take_the_next_token() {
        assert_eq!(
            clap("g16p --backend metal c.zkey w.wtns --self-verify true -vkey v.json").join(" "),
            "groth16 prove c.zkey w.wtns --backend=metal --self-verify=true --vkey=v.json"
        );
        assert_eq!(
            clap("g16p -backend=cpu").join(" "),
            "groth16 prove --backend=cpu"
        );
        assert_eq!(
            clap("ptt p.ptau --power 17 -power=22").join(" "),
            "powersoftau truncate p.ptau --power=17 --power=22"
        );
        assert_eq!(
            clap("ptv p.ptau --max-beacon-exp 40 --strict").join(" "),
            "powersoftau verify p.ptau --max-beacon-exp=40 --strict"
        );
        assert_eq!(
            clap("wc c.wasm i.json w.wtns --witness-timeout 5").join(" "),
            "wtns calculate c.wasm i.json w.wtns --witness-timeout=5"
        );
        assert_eq!(
            clap("ptc a b --expect abcd --allow-swap").join(" "),
            "powersoftau contribute a b --expect=abcd --allow-swap"
        );
        // `--check-random` is a flag of its own, not `check` taking `-random`.
        assert_eq!(
            clap("zkv a --check random -check=exact --check-random -check-exact b").join(" "),
            "zkey verify r1cs a b --check=random --check=exact --check-random --check-exact"
        );
    }

    #[test]
    fn extras_pass_through_untouched() {
        assert_eq!(
            clap("bench --artifacts d --reps 2"),
            ["bench", "--artifacts", "d", "--reps", "2"]
        );
        assert_eq!(
            clap("gnark export proof a b --raw"),
            ["gnark", "export", "proof", "a", "b", "--raw"]
        );
    }

    #[test]
    fn unknown_empty_and_unsupported_lines() {
        assert_eq!(norm(""), Parsed::NoCommand);
        assert_eq!(norm("-v"), Parsed::NoCommand);
        assert_eq!(norm("--help"), Parsed::Help { long: true });
        assert_eq!(norm("-help"), Parsed::Help { long: true });
        assert_eq!(norm("-h"), Parsed::Help { long: false });
        assert_eq!(
            norm("groth17 prove"),
            Parsed::Unknown(vec!["groth17".into(), "prove".into()])
        );
        // One word short of a command is not a prefix match.
        assert!(matches!(norm("powersoftau"), Parsed::Unknown(_)));
        match norm("pks") {
            Parsed::Unsupported(c) => assert_eq!(c.support, Never),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn curve_names_fold_like_snarkjs() {
        use snarkrs_field::CurveId;
        for ok in ["bn128", "BN128", "bn254", "alt_bn128", "altbn128", "Bn-254"] {
            assert_eq!(check_curve(ok).unwrap(), CurveId::Bn254, "{ok}");
        }
        for ok in ["bls12381", "BLS12-381", "bls12_381"] {
            assert_eq!(check_curve(ok).unwrap(), CurveId::Bls12_381, "{ok}");
        }
        let e = check_curve("secp256k1").unwrap_err().to_string();
        assert!(e.contains("Curve not supported"), "{e}");
    }

    #[test]
    fn change_ext_is_snarkjs_text_surgery() {
        assert_eq!(change_ext("challenge", "response"), "challenge.response");
        assert_eq!(change_ext("ch_0003.bin", "response"), "ch_0003.response");
        assert_eq!(change_ext("a.b.c", "response"), "a.b.response");
        assert_eq!(change_ext("./challenge", "response"), ".response");
        assert_eq!(change_ext("dir.d/challenge", "response"), "dir.response");
    }

    #[test]
    fn help_is_a_word_for_the_help_option() {
        assert_eq!(norm("help"), Parsed::Help { long: true });
        assert_eq!(clap("help g16p"), ["groth16", "prove", "--help"]);
        assert_eq!(
            clap("HELP zkey verify init").join(" "),
            "zkey verify init --help"
        );
        assert_eq!(clap("help bench"), ["bench", "--help"]);
        assert_eq!(clap("help groth17"), ["groth17", "--help"]);
        assert_eq!(clap("Groth16 -h"), ["groth16", "-h"]);
        assert_eq!(norm("Groth16"), Parsed::Unknown(vec!["groth16".into()]));
    }

    #[test]
    fn shortcuts_and_suggestions() {
        let find = |words: &str| {
            COMMANDS
                .iter()
                .find(|c| c.words().join(" ") == words)
                .unwrap()
        };
        assert_eq!(find("groth16 prove").shortcut().as_deref(), Some("g16p"));
        assert_eq!(find("zkey verify r1cs").shortcut().as_deref(), Some("zkv"));
        assert_eq!(find("r1cs info").shortcut().as_deref(), Some("ri"));
        assert!(COMMANDS.iter().all(|c| c.shortcut().is_some()));
        assert_eq!(commands_with_word("PROVE"), ["groth16 prove"]);
        assert_eq!(
            commands_with_word("beacon"),
            ["powersoftau beacon", "zkey beacon"]
        );
        assert!(commands_with_word("plonk").is_empty());
    }
}
