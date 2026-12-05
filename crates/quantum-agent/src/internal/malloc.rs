//! glibc trims a malloc arena's free top once it exceeds 128 KiB, and raises that limit only
//! after the program frees an mmapped block. Graph tasks on tokio workers seldom allocate blocks
//! that large, so each arena returns memory to the kernel after every burst of tasks and
//! faults it back in on the next. [`tune`] sets, once at startup, the limits glibc's adaptive
//! rule would settle on (mmap 32 MiB, trim 64 MiB); `mallopt` also turns that rule off.

/// The mmap threshold glibc's dynamic rule stops at on 64-bit (`DEFAULT_MMAP_THRESHOLD_MAX`).
pub const MMAP_THRESHOLD: usize = 32 << 20;
/// Twice the mmap threshold, as the dynamic rule sets it.
pub const TRIM_THRESHOLD: usize = 2 * MMAP_THRESHOLD;

/// Set glibc's mmap and trim thresholds to [`MMAP_THRESHOLD`] and [`TRIM_THRESHOLD`]. Call it
/// first thing in `main`. Returns true only if both thresholds were set: false off glibc, when
/// the environment already sets them (`MALLOC_TRIM_THRESHOLD_`, `MALLOC_MMAP_THRESHOLD_`, or any
/// `glibc.malloc.*` tunable), or if `mallopt` fails.
pub fn tune() -> bool {
    let user_set = ["MALLOC_TRIM_THRESHOLD_", "MALLOC_MMAP_THRESHOLD_"].iter().any(|k| std::env::var_os(k).is_some())
        || std::env::var("GLIBC_TUNABLES").is_ok_and(|t| t.contains("glibc.malloc."));
    if user_set {
        return false;
    }
    set_thresholds()
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[expect(unsafe_code)]
fn set_thresholds() -> bool {
    // SAFETY: mallopt takes plain integers and no pointers, and locks the arena itself, so it is
    // sound from any thread at any time. Both constants (32 and 64 MiB) fit in c_int.
    unsafe {
        libc::mallopt(libc::M_MMAP_THRESHOLD, MMAP_THRESHOLD as libc::c_int) == 1
            && libc::mallopt(libc::M_TRIM_THRESHOLD, TRIM_THRESHOLD as libc::c_int) == 1
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn set_thresholds() -> bool {
    false
}
