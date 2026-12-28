//! Exercise the real launcher and health checker without network or host settings.
#![cfg(unix)]

use std::fs;
use std::mem::DropGuard;
use std::os::unix::fs::{DirBuilderExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::process::Command;
use tokio::time::timeout;

use Outcome::{Refused, RolledBack, Success};

mod support;

const ID: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const READY: &str = r#"{"ready":true, "busy":false}"#;
const CONTAINER: &str = "lexis-server";
const CONNECTED: &str = "gpuhost:8765/lexis-server\n";
const CHECKER: &str = "target/release/lexis-health";

async fn finish(command: &mut Command) -> Result<Output> {
    command.stdin(Stdio::null()).kill_on_drop(true);
    Ok(timeout(Duration::from_secs(5), support::output(command)).await??)
}

#[derive(Clone, Copy, PartialEq)]
enum Outcome {
    Success,
    Refused,
    RolledBack,
}

struct Launcher {
    root: PathBuf,
    state: PathBuf,
    socket: PathBuf,
}

fn sandbox() -> Result<impl std::ops::Deref<Target = Launcher>> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    // Keep the sandbox path short enough that `.local/lexis-ssh` stays within
    // OpenSSH's 86-byte macOS sun_path limit (macOS temp_dir is ~56 bytes).
    let root = PathBuf::from("/tmp").canonicalize()?.join(format!(
        "lexis launcher {}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::DirBuilder::new().mode(0o700).create(&root)?;
    let state = root.join(".local");
    let app = DropGuard::new(
        Launcher {
            socket: state.join("lexis-ssh"),
            root,
            state,
        },
        |app| {
            let _ = fs::remove_dir_all(app.root);
        },
    );
    fs::create_dir(app.root.join("scripts"))?;
    support::copy_executable(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/lexis"),
        &app.root.join("scripts/lexis"),
    )?;
    fs::create_dir_all(app.root.join("target/release"))?;
    symlink(env!("CARGO_BIN_EXE_lexis-health"), app.root.join(CHECKER))?;
    fs::create_dir(&app.state)?;
    fs::write(app.state.join("connected"), CONNECTED)?;
    fs::write(&app.socket, "")?;

    // No inherited PATH. Missing mocks must never reach real tools.
    for path in [
        "/bin/bash",
        "/bin/cat",
        "/bin/mkdir",
        "/bin/rm",
        "/usr/bin/dirname",
        "/usr/bin/touch",
    ] {
        symlink(
            path,
            app.root
                .join(Path::new(path).file_name().context("tool name")?),
        )?;
    }
    app.fake("ssh", SSH)?;
    app.fake("docker", DOCKER)?;
    app.fake("curl", r#"echo "$HEALTH"; exit "$CURL_STATUS""#)?;
    app.fake("sleep", "exit 1")?;
    app.fake("cargo", "exit 1")?;
    app.fake(
        "target/release/lexis-cli",
        r#"printf "%s\n" "$@" > arguments"#,
    )?;
    Ok(app)
}

const SSH: &str = r#"
while test "$1" != -S; do shift; done
socket=$2
len=$(LC_ALL=C; printf '%s' "${#socket}")
test "$len" -le 86 || exit 1
case "$socket" in
    "$PWD/.local/lexis-ssh") ;;
    *) exit 1 ;;
esac
case " $* " in
    *" -O check "*) test -f "$socket" ;;
    *" -O exit "*) rm "$socket" ;;
    *" -fNM "*) test "$FORWARD_STATUS" = 0 && touch "$socket" ;;
    *) while test "$1" != gpuhost; do shift; done; shift; exec bash -c "$*" ;;
esac"#;

const DOCKER: &str = r#"
case "$1" in
    container)
        test "$2" = inspect && test "$3" = --format && test "$5" = "$NAME" || exit 1
        if test -f waited; then
            echo "$AFTER_WAIT_ID running $PUBLISHED"
        elif test -f started; then
            echo "$ID running $PUBLISHED"
        else
            echo "$ID $PHASE $BINDING"
        fi ;;
    start) test "$2" = "$ID" && test "$START_STATUS" = 0 && touch started ;;
    stop) test "$2" = "$ID" ;;
    *) exit 1 ;;
esac"#;

impl Launcher {
    fn fake(&self, name: &str, body: &str) -> Result<()> {
        support::write_executable(
            &self.root.join(name),
            &format!("#!/bin/bash\nset -eu\necho \"${{0##*/}} $*\" >> calls\n{body}\n"),
        )?;
        Ok(())
    }

    async fn run(
        &self,
        args: &[&str],
        changes: &[(&str, &str)],
        expected: Outcome,
    ) -> Result<String> {
        let action = *args.first().context("missing test action")?;
        let binding = "127.0.0.1:8765";
        let log = self.root.join("calls");
        fs::write(&log, "")?;
        let mut command = Command::new(self.root.join("scripts/lexis"));
        command
            .current_dir(&self.root)
            .env_clear()
            .env("PATH", std::env::join_paths([&self.root])?)
            .envs([
                ("LEXIS_HOST", "gpuhost"),
                ("ID", ID),
                ("NAME", CONTAINER),
                ("PHASE", "running"),
                ("FORWARD_STATUS", "0"),
                ("START_STATUS", "0"),
                ("AFTER_WAIT_ID", ID),
                ("BINDING", binding),
                ("PUBLISHED", binding),
                ("HEALTH", READY),
                ("CURL_STATUS", "0"),
            ])
            .envs(changes.iter().copied())
            .args(args);
        let result = finish(&mut command).await?;
        let calls = fs::read_to_string(log)?;
        assert_eq!(
            result.status.success(),
            expected == Success,
            "{args:?}: {result:?}\n{calls}"
        );
        self.check_ssh_calls(&calls);
        if expected != Success {
            assert!(!calls.contains("docker stop"));
            assert!(!calls.lines().any(|line| line.starts_with("lexis-cli ")));
            assert!(result.stdout.is_empty());
        }
        let closed = expected == RolledBack || (expected == Success && action == "stop");
        assert_eq!(
            calls.matches("-O exit").count(),
            usize::from(closed),
            "{calls}"
        );
        if expected == Success && matches!(action, "start" | "status") {
            let health = changes
                .iter()
                .find(|(k, _)| *k == "HEALTH")
                .map_or(READY, |(_, v)| *v);
            assert_eq!(String::from_utf8(result.stdout)?, format!("{health}\n"));
        }
        Ok(calls)
    }

    fn check_ssh_calls(&self, calls: &str) {
        let option = format!(" -S {}/lexis-ssh ", self.state.display());
        for call in calls.lines().filter(|line| line.starts_with("ssh ")) {
            assert!(call.contains(&option), "{call}");
            assert!(call.contains("ControlPersist=no"));
            if call.contains(" docker ") {
                assert!(call.contains("-n -o ControlMaster=no"));
            }
        }
    }

    async fn ok(&self, args: &[&str]) -> Result<String> {
        self.run(args, &[], Success).await
    }

    async fn refused(&self, args: &[&str]) -> Result<String> {
        self.run(args, &[], Refused).await
    }
}

#[tokio::test]
async fn running_container_is_reused_and_stopped_by_id() -> Result<()> {
    let app = sandbox()?;
    for action in ["start", "status"] {
        assert!(!app.ok(&[action]).await?.contains("docker start"));
    }
    let calls = app.ok(&["stop"]).await?;
    let (_, after_stop) = calls
        .split_once(&format!("docker stop {ID}"))
        .context("stop by id")?;
    assert!(after_stop.contains("-O exit"));
    Ok(())
}

#[tokio::test]
async fn cold_start_checks_configured_then_effective_custom_port() -> Result<()> {
    let app = sandbox()?;
    fs::remove_file(&app.socket)?;
    fs::write(app.state.join("service"), "lexis-test 18768\n")?;
    let mut options = vec![
        ("NAME", "lexis-test"),
        ("PHASE", "exited"),
        ("BINDING", "127.0.0.1:18768"),
    ];
    let wrong = app.run(&["start"], &options, RolledBack).await?;
    assert!(!wrong.contains("curl"));
    assert!(
        wrong
            .split_once("-fNM")
            .context("forward")?
            .1
            .contains("docker start")
    );
    let marker = app.state.join("connected");
    assert_eq!(fs::read_to_string(&marker)?, CONNECTED);
    fs::remove_file(app.root.join("started"))?;
    options.push(("PUBLISHED", "127.0.0.1:18768"));
    let calls = app.run(&["start"], &options, Success).await?;
    assert!(calls.contains(&format!("docker start {ID}")));
    assert!(calls.contains("127.0.0.1:8765:127.0.0.1:18768"));
    assert_eq!(fs::read_to_string(marker)?, "gpuhost:18768/lexis-test\n");
    Ok(())
}

#[tokio::test]
async fn failed_forward_never_starts_a_stopped_worker() -> Result<()> {
    let app = sandbox()?;
    fs::remove_file(&app.socket)?;
    let calls = app
        .run(
            &["start"],
            &[("PHASE", "exited"), ("FORWARD_STATUS", "1")],
            Refused,
        )
        .await?;
    assert!(calls.contains("-fNM"));
    assert!(!calls.contains("docker start"));
    Ok(())
}

#[tokio::test]
async fn failed_start_closes_only_a_new_tunnel() -> Result<()> {
    let app = sandbox()?;
    for expected in [Refused, RolledBack] {
        let calls = app
            .run(
                &["start"],
                &[("PHASE", "exited"), ("START_STATUS", "1")],
                expected,
            )
            .await?;
        assert!(calls.contains(&format!("docker start {ID}")));
        assert!(!calls.contains("curl"));
        assert_eq!(app.socket.exists(), expected == Refused);
        if expected == Refused {
            fs::remove_file(&app.socket)?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn invalid_health_closes_a_new_tunnel() -> Result<()> {
    let app = sandbox()?;
    fs::remove_file(&app.socket)?;
    app.run(&["start"], &[("HEALTH", "{}")], RolledBack).await?;
    assert!(!app.socket.exists());
    Ok(())
}

#[tokio::test]
async fn replacement_during_health_wait_is_rejected() -> Result<()> {
    let app = sandbox()?;
    fs::remove_file(&app.socket)?;
    app.fake("curl", r#"test -f waited || exit 7; echo "$HEALTH""#)?;
    app.fake("sleep", "touch waited")?;
    let calls = app
        .run(
            &["start"],
            &[("AFTER_WAIT_ID", &"b".repeat(64))],
            RolledBack,
        )
        .await?;
    assert!(calls.contains("sleep 2"));
    assert_eq!(calls.matches("curl ").count(), 2);
    Ok(())
}

#[tokio::test]
async fn wrong_port_or_public_binding_never_reaches_health() -> Result<()> {
    let app = sandbox()?;
    for action in ["start", "status", "stop"] {
        for binding in [
            "127.0.0.1:18768",
            "0.0.0.0:8765",
            "",
            "127.0.0.1:8765 0.0.0.0:8765",
        ] {
            let calls = app.run(&[action], &[("BINDING", binding)], Refused).await?;
            assert!(!calls.contains("curl"));
            assert!(!calls.contains("docker start"));
        }
    }
    Ok(())
}

#[tokio::test]
async fn stop_requires_verified_idle_worker() -> Result<()> {
    let app = sandbox()?;
    app.run(&["stop"], &[("CURL_STATUS", "28")], Refused)
        .await?;
    for health in [
        "{}",
        "invalid",
        "[]",
        "false",
        r#"{"ready":true, "busy":true}"#,
        r#"{"ready":false, "busy":false}"#,
        r#"{"ready":true, "busy":"false"}"#,
        r#"{"ready":1, "busy":false}"#,
        r#"{"ready":true, "busy":0}"#,
        r#"{"ready":true, "busy":null}"#,
        r#"{"ready":true}"#,
        r#"{"ready":true, "busy":false} invalid"#,
    ] {
        app.run(&["stop"], &[("HEALTH", health)], Refused).await?;
    }
    let busy = r#"{"ready":true, "busy":true}"#;
    app.run(&["status"], &[("HEALTH", busy)], Success).await?;
    fs::remove_file(&app.socket)?;
    app.refused(&["stop"]).await?;
    Ok(())
}

#[tokio::test]
async fn existing_tunnel_must_match() -> Result<()> {
    let app = sandbox()?;
    fs::write(app.state.join("connected"), "other\n")?;
    for action in ["start", "status", "stop"] {
        assert!(!app.refused(&[action]).await?.contains("docker"));
    }
    Ok(())
}

#[tokio::test]
async fn saved_host_starts_a_stopped_container_through_a_new_tunnel() -> Result<()> {
    let app = sandbox()?;
    fs::write(app.state.join("host"), "gpuhost\n")?;
    fs::remove_file(&app.socket)?;
    for action in ["status", "stop"] {
        assert!(!app.refused(&[action]).await?.contains("docker"));
    }
    let calls = app
        .run(
            &["start"],
            &[("PHASE", "exited"), ("LEXIS_HOST", "")],
            Success,
        )
        .await?;
    assert!(calls.contains("127.0.0.1:8765:127.0.0.1:8765"));
    assert!(calls.contains(&format!("docker start {ID}")));
    assert_eq!(fs::read_to_string(app.state.join("connected"))?, CONNECTED);
    for action in ["status", "stop"] {
        let calls = app.ok(&[action]).await?;
        assert!(calls.contains("http://127.0.0.1:8765/health"));
        assert!(!calls.contains("-fNM"));
        if action == "stop" {
            assert!(calls.contains(&format!("docker stop {ID}")));
        }
    }
    assert!(!app.socket.exists());
    Ok(())
}

#[tokio::test]
async fn client_arguments_pass_through_unchanged() -> Result<()> {
    let app = sandbox()?;
    let arguments = app.root.join("arguments");
    for args in [
        &["--wav", "sample dictation.wav", "--correction", "--json"][..],
        &["--mic", "--profile", "terminal", "--term", "two words"],
        &["--mic", "--term", "--url", "--term", "--json"],
    ] {
        app.ok(args).await?;
        assert_eq!(
            fs::read_to_string(&arguments)?,
            format!("{}\n", args.join("\n"))
        );
    }
    Ok(())
}

#[tokio::test]
async fn management_commands_never_ignore_extra_arguments() -> Result<()> {
    let app = sandbox()?;
    for action in ["start", "status", "stop"] {
        for extra in ["extra", "--json", "--url=ws://localhost:8765"] {
            assert!(app.refused(&[action, extra]).await?.is_empty());
        }
    }
    Ok(())
}

#[tokio::test]
async fn missing_checker_is_built_before_contacting_the_host() -> Result<()> {
    let app = sandbox()?;
    fs::rename(app.root.join(CHECKER), app.root.join("built"))?;
    let calls = app.refused(&["start"]).await?;
    assert!(calls.starts_with("cargo build "));
    assert!(!calls.contains("ssh "));
    app.fake("cargo", "exit 0")?;
    assert!(!app.refused(&["start"]).await?.contains("ssh "));
    app.fake("cargo", "/bin/mv built target/release/lexis-health")?;
    let calls = app.ok(&["start"]).await?;
    assert!(calls.starts_with("cargo build "));
    assert!(calls.contains("--target-dir "));
    assert!(calls.contains("/target --locked --release -p lexis-cli"));
    assert!(!app.ok(&["status"]).await?.contains("cargo "));
    Ok(())
}

#[tokio::test]
async fn bloop_checks_the_reported_language_and_proofreader_before_launch() -> Result<()> {
    let app = sandbox()?;
    let examples = Path::new("examples/bloop");
    fs::create_dir_all(app.root.join(examples))?;
    let plain = "Bloop with Lexis.command";
    let proofreading = "Bloop with Lexis Proofreading.command";
    for name in [plain, proofreading] {
        let path = examples.join(name);
        support::copy_executable(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(&path),
            &app.root.join(path),
        )?;
    }
    app.fake("pgrep", "exit 1")?;
    app.fake("scripts/lexis", r#"[[ $* == start ]] && echo "$HEALTH""#)?;
    for binary in [".local/bloop-core", ".local/bloop-proofread"] {
        app.fake(
            binary,
            r#"echo "${0##*/} $BLOOP_CORE_CORRECTION $BLOOP_CORE_PORT""#,
        )?;
    }

    for (fields, raw, corrected) in [
        (r#""proofreader":true"#, false, false),
        (
            r#""language":"fr","proofreader":false,"nested":{"proofreader":true}"#,
            true,
            false,
        ),
        (r#""language":"fr","proofreader":"true""#, true, false),
        (
            r#""language" : "fr","proofreader":true,"nested":{"language":"en"}"#,
            true,
            true,
        ),
        (r#""nested":{"language":"de"}"#, false, false),
        (
            r#""language":"en","proofreader":true,"nested":{"language":"fr"}"#,
            false,
            false,
        ),
        (r#""language":"unklang","proofreader":true"#, false, false),
        (r#""language":null,"proofreader":true"#, false, false),
        (r#""language":false,"proofreader":true"#, false, false),
        (r#""language":["fr"],"proofreader":true"#, false, false),
    ] {
        for (name, allowed, expected) in [
            (plain, raw, "bloop-core 0 8765"),
            (proofreading, corrected, "bloop-proofread 1 8765"),
        ] {
            let mut command = Command::new(app.root.join(examples).join(name));
            command
                .current_dir(&app.root)
                .env_clear()
                .env("PATH", &app.root)
                .env(
                    "HEALTH",
                    format!(r#"{{"ready":true,"busy":false,{fields}}}"#),
                );
            let output = finish(&mut command).await?;
            assert_eq!(output.status.success(), allowed, "{fields}: {output:?}");
            let stdout = String::from_utf8(output.stdout)?;
            if allowed {
                assert_eq!(stdout.lines().last(), Some(expected));
            } else {
                assert!(stdout.is_empty());
                let message = if raw { "proofreader" } else { "language" };
                assert!(String::from_utf8(output.stderr)?.contains(message));
            }
        }
    }

    // Reject unknown and extra arguments instead of silently launching unproofread.
    for bad_args in [&["--proofreading"][..], &["--proofread", "extra"][..]] {
        let mut command = Command::new(app.root.join(examples).join(plain));
        command
            .current_dir(&app.root)
            .env_clear()
            .env("PATH", &app.root)
            .env(
                "HEALTH",
                r#"{"ready":true,"busy":false,"language":"fr","proofreader":true}"#,
            )
            .args(bad_args);
        let output = finish(&mut command).await?;
        assert_eq!(output.status.code(), Some(1), "{bad_args:?}: {output:?}");
        assert!(output.stdout.is_empty(), "{bad_args:?}");
        assert!(!output.stderr.is_empty(), "{bad_args:?}");
    }
    Ok(())
}

#[tokio::test]
async fn help_and_version_flags_skip_host_and_tunnel_setup() -> Result<()> {
    let app = sandbox()?;
    for flag in ["-h", "--help", "-V", "--version"] {
        let log = app.root.join("calls");
        fs::write(&log, "")?;
        let mut command = Command::new(app.root.join("scripts/lexis"));
        command
            .current_dir(&app.root)
            .env_clear()
            .env("PATH", std::env::join_paths([&app.root])?)
            .arg(flag);
        let output = finish(&mut command).await?;
        assert!(output.status.success(), "{flag}: {output:?}");
        if matches!(flag, "-h" | "--help") {
            assert!(!output.stdout.is_empty(), "{flag}");
        }
        let calls = fs::read_to_string(&log)?;
        assert!(
            !calls.contains("ssh ") && !calls.contains("docker ") && !calls.contains("curl "),
            "{flag}: {calls}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn service_file_accepts_no_trailing_newline_and_rejects_multiline() -> Result<()> {
    let app = sandbox()?;
    // Single line without trailing newline succeeds.
    fs::write(app.state.join("service"), "lexis-test 18768")?;
    fs::write(app.state.join("connected"), "gpuhost:18768/lexis-test\n")?;
    app.run(
        &["status"],
        &[("NAME", "lexis-test"), ("BINDING", "127.0.0.1:18768")],
        Success,
    )
    .await?;

    // Multi-line service files (including trailing blank lines) are rejected.
    for invalid in [
        "lexis-test 18768\nother 1234",
        "lexis-test 18768\nother 1234\n",
        "lexis-test 18768\n\n",
        "",
    ] {
        fs::write(app.state.join("service"), invalid)?;
        let calls = app
            .run(
                &["status"],
                &[("NAME", "lexis-test"), ("BINDING", "127.0.0.1:18768")],
                Refused,
            )
            .await?;
        assert!(calls.is_empty(), "{invalid:?}: {calls}");
    }
    Ok(())
}

#[tokio::test]
async fn long_root_uses_short_socket_path_under_macos_sun_path_limit() -> Result<()> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let tmp_base = PathBuf::from("/tmp").join(format!("lx-{}-{seq}", std::process::id()));
    fs::DirBuilder::new().mode(0o700).create(&tmp_base)?;
    let _tmp_guard = DropGuard::new(tmp_base.clone(), |dir| {
        let _ = fs::remove_dir_all(dir);
    });

    // Build a root whose `.local/lexis-ssh` path is exactly 88 bytes (above OpenSSH's 86-byte
    // macOS limit but below the old 100-byte threshold).
    let suffix = "/.local/lexis-ssh";
    let pad_len = 88_usize.saturating_sub(tmp_base.as_os_str().len() + 1 + suffix.len());
    let root = tmp_base.join("a".repeat(pad_len));
    let expected_raw_sock = format!("{}{suffix}", root.display());
    assert_eq!(expected_raw_sock.len(), 88);
    fs::DirBuilder::new().mode(0o700).create(&root)?;
    let state = root.join(".local");
    fs::create_dir(&state)?;
    fs::create_dir(root.join("scripts"))?;
    support::copy_executable(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/lexis"),
        &root.join("scripts/lexis"),
    )?;
    fs::create_dir_all(root.join("target/release"))?;
    symlink(env!("CARGO_BIN_EXE_lexis-health"), root.join(CHECKER))?;

    for path in [
        "/bin/bash",
        "/bin/cat",
        "/bin/chmod",
        "/bin/mkdir",
        "/bin/rm",
        "/usr/bin/dirname",
        "/usr/bin/id",
        "/usr/bin/touch",
        "/usr/bin/shasum",
        "/usr/bin/cksum",
    ] {
        if Path::new(path).exists() {
            symlink(
                path,
                root.join(Path::new(path).file_name().context("name")?),
            )?;
        }
    }

    let sock_record = root.join("sock_path");
    let ssh_mock = format!(
        "#!/bin/bash\nset -eu\nwhile test \"$1\" != -S; do shift; done\nsocket=$2\nlen=$(LC_ALL=C; printf '%s' \"${{#socket}}\")\ntest \"$len\" -le 86 || exit 1\nprintf '%s' \"$socket\" > \"{}\"\ncase \" $* \" in\n  *\" -O check \"*) test -f \"$socket\" ;;\n  *\" -O exit \"*) rm -f \"$socket\" ;;\n  *\" -fNM \"*) touch \"$socket\" ;;\n  *) while test \"$1\" != gpuhost; do shift; done; shift; exec bash -c \"$*\" ;;\nesac\n",
        sock_record.display()
    );
    support::write_executable(&root.join("ssh"), &ssh_mock)?;
    support::write_executable(
        &root.join("docker"),
        &format!("#!/bin/bash\necho \"{ID} running 127.0.0.1:8765\"\n"),
    )?;
    support::write_executable(
        &root.join("curl"),
        &format!("#!/bin/bash\necho '{READY}'\n"),
    )?;

    // Case 1: 88-byte `.local/lexis-ssh` falls back to short TMPDIR socket <= 86 bytes.
    let mut command = Command::new(root.join("scripts/lexis"));
    command
        .current_dir(&root)
        .env_clear()
        .env("PATH", std::env::join_paths([&root])?)
        .env("TMPDIR", &tmp_base)
        .env("LEXIS_HOST", "gpuhost")
        .arg("start");
    let output = finish(&mut command).await?;
    assert!(output.status.success(), "{output:?}");

    let sock_path = fs::read_to_string(&sock_record)?;
    assert!(
        sock_path.len() <= 86,
        "socket path exceeds macOS OpenSSH 86-byte limit ({} bytes): {sock_path}",
        sock_path.len()
    );
    assert!(!sock_path.starts_with(root.to_str().context("utf8 root")?));
    let sock_parent = Path::new(&sock_path).parent().context("socket parent")?;
    use std::os::unix::fs::PermissionsExt;
    let mode = fs::metadata(sock_parent)?.permissions().mode() & 0o777;
    assert_eq!(
        mode, 0o700,
        "socket directory must be mode 0700: {sock_parent:?}"
    );

    // Case 2: Long TMPDIR also falls back to `/tmp/lexis-<uid>` with socket <= 86 bytes.
    let long_tmp = tmp_base.join("t".repeat(80));
    fs::DirBuilder::new().mode(0o700).create(&long_tmp)?;
    fs::remove_file(&sock_record)?;
    let mut long_tmp_cmd = Command::new(root.join("scripts/lexis"));
    long_tmp_cmd
        .current_dir(&root)
        .env_clear()
        .env("PATH", std::env::join_paths([&root])?)
        .env("TMPDIR", &long_tmp)
        .env("LEXIS_HOST", "gpuhost")
        .arg("start");
    let long_tmp_output = finish(&mut long_tmp_cmd).await?;
    assert!(long_tmp_output.status.success(), "{long_tmp_output:?}");

    let fallback_sock = fs::read_to_string(&sock_record)?;
    assert!(
        fallback_sock.len() <= 86,
        "fallback socket path exceeds 86 bytes ({} bytes): {fallback_sock}",
        fallback_sock.len()
    );
    assert!(
        fallback_sock.starts_with("/tmp/lexis-"),
        "expected /tmp/lexis-<uid> fallback, got: {fallback_sock}"
    );
    let fallback_parent = Path::new(&fallback_sock)
        .parent()
        .context("fallback parent")?;
    let fallback_mode = fs::metadata(fallback_parent)?.permissions().mode() & 0o777;
    assert_eq!(
        fallback_mode, 0o700,
        "fallback socket directory must be mode 0700: {fallback_parent:?}"
    );
    Ok(())
}

#[tokio::test]
async fn sigterm_during_cold_start_wait_closes_new_tunnel() -> Result<()> {
    let app = sandbox()?;
    fs::remove_file(&app.socket)?;
    app.fake("curl", "exit 7")?;
    app.fake("sleep", "touch sleeping; exec /bin/sleep 30")?;
    let log = app.root.join("calls");
    fs::write(&log, "")?;

    let mut command = Command::new(app.root.join("scripts/lexis"));
    command
        .current_dir(&app.root)
        .env_clear()
        .env("PATH", std::env::join_paths([&app.root])?)
        .envs([
            ("LEXIS_HOST", "gpuhost"),
            ("ID", ID),
            ("NAME", CONTAINER),
            ("PHASE", "running"),
            ("FORWARD_STATUS", "0"),
            ("START_STATUS", "0"),
            ("AFTER_WAIT_ID", ID),
            ("BINDING", "127.0.0.1:8765"),
            ("PUBLISHED", "127.0.0.1:8765"),
            ("HEALTH", READY),
            ("CURL_STATUS", "7"),
        ])
        .arg("start")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let child = support::spawn(&mut command)?;
    let pid = child.id().context("no pid")?;

    let sleeping = app.root.join("sleeping");
    timeout(Duration::from_secs(5), async {
        while !sleeping.exists() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .context("launcher never entered cold-start sleep")?;

    let kill_status =
        support::status(Command::new("/bin/kill").arg("-TERM").arg(pid.to_string())).await?;
    assert!(kill_status.success());

    let output = timeout(Duration::from_secs(5), child.wait_with_output()).await??;
    assert_eq!(output.status.code(), Some(143), "{output:?}");
    let calls = fs::read_to_string(&log)?;
    assert_eq!(calls.matches("-O exit").count(), 1, "{calls}");
    assert!(!app.socket.exists(), "new tunnel socket was left behind");
    Ok(())
}

#[tokio::test]
async fn cold_start_rechecks_container_state_and_fails_fast_when_exited() -> Result<()> {
    let app = sandbox()?;
    fs::remove_file(&app.socket)?;
    app.fake("curl", "exit 7")?;
    app.fake(
        "sleep",
        r#"count=0; if test -f sleep_count; then count=$(cat sleep_count); fi; count=$((count + 1)); echo "$count" > sleep_count; if test "$count" -ge 10; then touch waited; fi"#,
    )?;
    let calls = app
        .run(
            &["start"],
            &[
                ("PUBLISHED", "127.0.0.1:8765"),
                ("AFTER_WAIT_ID", &"b".repeat(64)),
            ],
            RolledBack,
        )
        .await?;
    assert_eq!(calls.matches("sleep 2").count(), 10, "{calls}");
    assert!(!app.socket.exists());
    Ok(())
}
