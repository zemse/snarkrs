//! What `snarkrs speed` measured on this machine, kept for `--backend auto`:
//! [`snarkrs_lib::profile`], with what became of the file on stderr.

use std::sync::OnceLock;

pub use snarkrs_lib::profile::*;

use crate::log;

/// The profile of this machine and binary, read once a process; `None` with a debug line
/// that says why. Its thread count is left to the caller, whose pool `--threads` sizes.
pub fn current() -> Option<&'static Profile> {
    static READ: OnceLock<Option<Profile>> = OnceLock::new();
    let read = READ.get_or_init(|| {
        let read = Profile::load_of_this_build();
        read.map_err(|why| log::debug(format_args!("speed profile: {why}")))
            .ok()
    });
    read.as_ref()
}

/// Keeps `new` for `auto`, with what an earlier run of this machine and binary left that is
/// worth more, and says so on stderr. Best effort: a profile that cannot be written costs
/// the next `auto` its fixed rule.
pub fn save(new: Vec<Entry>) {
    match snarkrs_lib::profile::save(new) {
        Ok(Saved::At { path, kept: 0, .. }) => {
            log::raw(&format!("saved for --backend auto: {}", path.display()))
        }
        Ok(Saved::At { path, kept, of }) => log::raw(&format!(
            "saved for --backend auto: {}, but {kept} of {of} commands keep an earlier run's \
             figures, which are surer; remove the file to start over",
            path.display()
        )),
        Ok(Saved::NothingToCompare) => {
            log::raw("no profile saved: --backend auto needs a GPU backend measured beside the CPU")
        }
        Ok(_) => {}
        Err(e) => log::warn(format_args!("no profile saved: {e}")),
    }
}
