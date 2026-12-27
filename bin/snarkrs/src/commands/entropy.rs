//! What the four contributions from a contributor's own entropy do before they draw a key:
//! say what they build on, make sure the key's memory will be locked, and ask for the text.

use anyhow::{bail, Context, Result};
use snarkrs_ceremony::memory::{self, MemoryReport, SecretMemory};
use snarkrs_ceremony::transcript::{parse_digest, Digest};
use snarkrs_ceremony::{CeremonyCurve, CeremonyError, ContributeOptions, ContributionState};
use snarkrs_field::secmem::Locked;
use snarkrs_msm::KeyScale;

use crate::{interrupt, log};

/// `--entropy` as snarkjs reads it, and what guards the key it goes into. Ours but for the
/// first.
#[derive(clap::Args)]
pub(crate) struct Entropy {
    /// Mixed with 64 bytes from the OS CSPRNG. Asked for when absent, as snarkjs does, and
    /// not shown as it is typed. Given here it is in the process list and in the shell's
    /// history.
    #[arg(
        short,
        long,
        value_name = "TEXT",
        require_equals = true,
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    entropy: Option<String>,
    /// Refuse a file that is not at this hash: the one printed before the prompt, which the
    /// last contributor published. Hex in any case and spacing, so the four rows a
    /// contribution prints can be pasted.
    #[arg(long, value_name = "HASH", value_parser = parse_digest)]
    expect: Option<Digest>,
    /// Contribute even if the memory of the key cannot be locked and the machine has swap,
    /// where the key could be written to and outlive the process.
    #[arg(long)]
    allow_swap: bool,
}

/// The contributor's text, in locked memory.
pub(crate) struct Text(Locked<u8>);

impl Text {
    pub(crate) fn as_str(&self) -> &str {
        core::str::from_utf8(&self.0).expect("checked when it was read")
    }
}

/// Bytes a text is first given room for: a terminal's longest line.
const TEXT: usize = 4096;

/// What the state a contribution builds on is called on the screen.
#[derive(Clone, Copy)]
pub(crate) enum Phase {
    Ptau,
    Zkey,
}

impl Entropy {
    /// Say what `state` is and refuse another than `--expect`'s, make sure of the memory,
    /// then have the text. Nothing is asked for a contribution that would be refused.
    pub(crate) fn ready<C: CeremonyCurve>(
        self,
        phase: Phase,
        state: &ContributionState,
        key: &dyn KeyScale<C>,
    ) -> Result<(Text, Options)> {
        let hash = match (phase, state.contributions) {
            (Phase::Ptau, _) => "Current Challenge Hash",
            (Phase::Zkey, 0) => "Circuit Hash",
            (Phase::Zkey, _) => "Its Contribution Hash",
        };
        let mut lines = match (state.contributions, &state.last_name) {
            (0, _) => "building on a file with no contributions yet.".to_string(),
            (1, None) => "building on 1 contribution, which has no name.".to_string(),
            (n, None) => format!("building on {n} contributions; the last has no name."),
            (1, Some(name)) => format!("building on 1 contribution, {name:?}."),
            (n, Some(name)) => format!("building on {n} contributions; the last is {name:?}."),
        };
        lines.push('\n');
        lines.push_str(&log::format_hash(&state.hash, &format!("{hash}:")));
        log::raw(&lines);
        self.ready_at(&state.hash, key)
    }

    /// [`Self::ready`] for a file whose state is not printed here, at `hash`.
    pub(crate) fn ready_at<C: CeremonyCurve>(
        self,
        hash: &Digest,
        key: &dyn KeyScale<C>,
    ) -> Result<(Text, Options)> {
        if let Some(want) = self.expect.filter(|want| want != hash) {
            return Err(CeremonyError::OtherState {
                expected: Box::new(want),
                found: Box::new(*hash),
            }
            .into());
        }
        let options = Options {
            memory: match self.allow_swap {
                true => SecretMemory::BestEffort,
                false => SecretMemory::LockedOrNoSwap,
            },
            expect: self.expect,
        };
        interrupt::watch_if_ours();
        // With room for the text, which the contribution will find locked beside it.
        let text = Locked::<u8>::with_capacity(TEXT);
        let checked = memory::check::<C>(options.memory, key);
        drop(text);
        match checked {
            Ok(report) => {
                if let Some(why) = &report.failure {
                    let swap = match report.swap {
                        true => "it may be written to swap and outlive the process",
                        false => "this machine has no swap to write it to",
                    };
                    log::warn(format!("the key's memory is not locked ({why}); {swap}"));
                }
            }
            Err(CeremonyError::NotLocked(report)) => bail!(refusal(&report)),
            Err(e) => return Err(e.into()),
        }
        let text = match self.entropy.filter(|e| !e.is_empty()) {
            Some(given) => {
                log::warn(
                    "the text given with -e is in the process list, and in the history of the \
                     shell; left out, it is asked for and not shown",
                );
                let mut given = given.into_bytes();
                let mut text = Locked::with_capacity(given.len());
                text.extend_from_slice(&given);
                snarkrs_field::wipe::wipe(&mut given);
                Text(text)
            }
            None => ask()?,
        };
        Ok((text, options))
    }

    /// The hash asked for, if one was.
    pub(crate) fn expects(&self) -> bool {
        self.expect.is_some()
    }
}

/// How a contribution runs once its text is in.
pub(crate) struct Options {
    memory: SecretMemory,
    expect: Option<Digest>,
}

impl Options {
    /// `options` with these.
    pub(crate) fn on(&self, options: &ContributeOptions) -> ContributeOptions {
        let options = options.clone().with_memory(self.memory);
        match self.expect {
            Some(hash) => options.expecting(hash),
            None => options,
        }
    }
}

/// Why nothing was asked, and what to do about it.
fn refusal(report: &MemoryReport) -> String {
    let mb = |bytes: u64| bytes.div_ceil(1 << 20);
    let limit = match report.limit {
        Some(limit) => format!(", and this process may lock {} MB", mb(limit)),
        None => String::new(),
    };
    // And a megabyte for the text and what a page's end wastes.
    let kb = (report.needed as u64).div_ceil(1 << 10) + 1024;
    let raise = if cfg!(windows) {
        String::new()
    } else {
        format!("raise the limit (`ulimit -l {kb}` from a shell that may, as root's), ")
    };
    let swapoff = match cfg!(target_os = "linux") {
        true => "turn swap off (`swapoff -a` as root), ",
        false => "",
    };
    format!(
        "the memory of your key cannot be locked in RAM ({}), and this machine has swap, where \
         the key could be written to and outlive the process. It takes {} MB{limit}. Either \
         {raise}{swapoff}use fewer threads (RAYON_NUM_THREADS), or pass --allow-swap to take \
         the risk. Nothing was drawn or written",
        report.failure.as_deref().unwrap_or("no reason given"),
        mb(report.needed as u64),
    )
}

/// `getRandomRng` in snarkjs' `misc.js`: the contributor is asked until they type something.
/// A closed stdin is an error rather than snarkjs' silent exit, so a script that forgot `-e`
/// fails instead of hanging.
fn ask() -> Result<Text> {
    use std::io::Write;
    let quiet = interrupt::Quiet::new();
    if quiet.is_some() {
        log::raw("The text is not shown as you type it.");
    }
    loop {
        print!("Enter a random text. (Entropy): ");
        std::io::stdout().flush()?;
        let line = read_line().context("reading the entropy")?;
        let Some(line) = line else {
            bail!("no entropy: stdin closed before a line was read. Pass -e=TEXT");
        };
        if !line.0.is_empty() {
            return Ok(line);
        }
    }
}

/// A line of standard input without its end, `None` when there is no more. A byte at a time
/// into locked memory: a buffered reader keeps what it read.
fn read_line() -> std::io::Result<Option<Text>> {
    let mut line = Locked::with_capacity(TEXT);
    let mut any = false;
    while let Some(byte) = read_byte()? {
        any = true;
        if byte == b'\n' {
            break;
        }
        line.push(byte);
    }
    let end = line.iter().rposition(|b| *b != b'\r').map_or(0, |i| i + 1);
    line.resize(end, 0);
    if core::str::from_utf8(&line).is_err() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "the text is not UTF-8",
        ));
    }
    Ok(any.then_some(Text(line)))
}

#[cfg(unix)]
fn read_byte() -> std::io::Result<Option<u8>> {
    let mut byte = 0u8;
    loop {
        // SAFETY: one byte into a local.
        match unsafe { libc::read(0, (&raw mut byte).cast(), 1) } {
            1 => return Ok(Some(byte)),
            0 => return Ok(None),
            _ => {
                let e = std::io::Error::last_os_error();
                if e.kind() != std::io::ErrorKind::Interrupted {
                    return Err(e);
                }
            }
        }
    }
}

/// Through std's buffer, which reads a console as UTF-16 and turns it into UTF-8, and keeps
/// the line until the next: not zeroed.
#[cfg(not(unix))]
fn read_byte() -> std::io::Result<Option<u8>> {
    use std::io::Read;
    let mut byte = [0u8; 1];
    let got = std::io::stdin().lock().read(&mut byte)?;
    Ok((got == 1).then_some(byte[0]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hash_is_read_as_it_is_printed() {
        let hash: Digest = core::array::from_fn(|i| (i * 37) as u8);
        let block = log::format_hash(&hash, "");
        assert_eq!(parse_digest(&block).unwrap(), hash);
        let hex = hex::encode(hash);
        assert_eq!(parse_digest(&hex.to_uppercase()).unwrap(), hash);
        for (text, why) in [
            ("", "shorter"),
            (&hex[1..], "shorter"),
            (&format!("{hex}0"), "longer"),
            (&hex.replace('a', "g"), "another character"),
        ] {
            let e = parse_digest(text).unwrap_err().to_string();
            assert!(e.contains(why), "{e}");
        }
    }
}
