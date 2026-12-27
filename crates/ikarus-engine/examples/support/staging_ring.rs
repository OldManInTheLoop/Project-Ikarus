//! B70 expert staging only. Call before creating output files or loading Level Zero.
use std::{env, io, os::unix::process::CommandExt, process::Command};

/// Intel reads its environment at process initialization. Re-exec the same Linux
/// image once, without mutating the parent environment or a live driver.
pub fn prepare(is_b70: bool) -> io::Result<()> {
    if !is_b70 {
        return Ok(());
    }
    match env::var_os("IKARUS_STAGING_RING").as_deref() {
        Some(x) if x == "driver" => return Ok(()),
        None => (),
        Some(x) if x == "ram" => (),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "IKARUS_STAGING_RING must be ram or driver",
            ));
        }
    }
    // Respect explicit driver configuration, including a disabled debug reader.
    // The placement also terminates the re-exec path.
    if env::var_os("DirectSubmissionBufferPlacement").is_some()
        || env::var_os("NEOReadDebugKeys").is_some_and(|x| x != "1")
    {
        return Ok(());
    }
    let mut args = env::args_os();
    let mut cmd = Command::new("/proc/self/exe");
    if let Some(first) = args.next() {
        cmd.arg0(first);
    }
    Err(cmd
        .args(args)
        .env("NEOReadDebugKeys", "1")
        .env("DirectSubmissionBufferPlacement", "1")
        .exec())
}
