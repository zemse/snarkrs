//! How much memory the machine has, for sizing what the prover precomputes per key and
//! what the ceremony keeps in RAM before it spills to disk.

/// Physical memory in bytes: `hw.memsize` on macOS, `MemTotal` on Linux.
pub fn total() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        sysctl_u64(c"hw.memsize")
    }
    #[cfg(target_os = "linux")]
    {
        meminfo("MemTotal:")
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// Memory the kernel could hand out now without swapping: `MemAvailable` on Linux, and
/// on macOS `hw.memsize` scaled by `kern.memorystatus_level`, the percentage of memory
/// the pressure monitor counts as free.
pub fn available() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let level = sysctl_u32(c"kern.memorystatus_level")?;
        Some(total()? / 100 * u64::from(level.min(100)))
    }
    #[cfg(target_os = "linux")]
    {
        meminfo("MemAvailable:")
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

#[cfg(target_os = "macos")]
extern "C" {
    fn sysctlbyname(
        name: *const core::ffi::c_char,
        oldp: *mut core::ffi::c_void,
        oldlenp: *mut usize,
        newp: *mut core::ffi::c_void,
        newlen: usize,
    ) -> core::ffi::c_int;
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &core::ffi::CStr) -> Option<u64> {
    let mut v = 0u64;
    let mut len = size_of::<u64>();
    // SAFETY: `v` is `len` writable bytes, and no new value is passed.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&raw mut v).cast(),
            &mut len,
            core::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && len == size_of::<u64>()).then_some(v)
}

#[cfg(target_os = "macos")]
fn sysctl_u32(name: &core::ffi::CStr) -> Option<u32> {
    let mut v = 0u32;
    let mut len = size_of::<u32>();
    // SAFETY: as in `sysctl_u64`.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&raw mut v).cast(),
            &mut len,
            core::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && len == size_of::<u32>()).then_some(v)
}

/// A `/proc/meminfo` line's value, which the kernel gives in kB.
#[cfg(target_os = "linux")]
fn meminfo(key: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with(key))?;
    let kb: u64 = line[key.len()..]
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kb * 1024)
}

#[cfg(test)]
mod tests {
    #[test]
    fn available_is_at_most_total() {
        if let (Some(t), Some(a)) = (super::total(), super::available()) {
            assert!(t > 0 && a <= t, "{a} > {t}");
        }
    }
}
