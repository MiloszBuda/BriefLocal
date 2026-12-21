use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tauri::{Manager, RunEvent, WindowEvent};
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

#[cfg(windows)]
use std::ffi::c_void;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

const DEFAULT_DEV_BACKEND_URL: &str = "http://127.0.0.1:8000";
const HEALTH_POLL_TIMEOUT_SECS: u64 = 30;
const HEALTH_POLL_INTERVAL_MS: u64 = 200;
const HEALTH_CONNECT_TIMEOUT_MS: u32 = 300;
const HEALTH_READ_TIMEOUT_MS: u64 = 6000;
const GRACEFUL_SHUTDOWN_WAIT_MS: u64 = 1500;
const GRACEFUL_SHUTDOWN_POLL_MS: u64 = 50;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[cfg(windows)]
mod win_job {
    use super::c_void;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    const PROCESS_SET_QUOTA: u32 = 0x0100;
    const PROCESS_TERMINATE: u32 = 0x0001;

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            h_job: *mut c_void,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn OpenProcess(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_process_id: u32,
        ) -> *mut c_void;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    /// RAII wrapper for a Windows Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
    pub struct WinJobObject {
        handle: *mut c_void,
    }

    unsafe impl Send for WinJobObject {}
    unsafe impl Sync for WinJobObject {}

    impl Drop for WinJobObject {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    CloseHandle(self.handle);
                }
                self.handle = std::ptr::null_mut();
            }
        }
    }

    impl WinJobObject {
        pub fn create_and_assign(pid: u32) -> Result<Self, String> {
            unsafe {
                let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
                if job.is_null() {
                    return Err("CreateJobObjectW returned NULL".to_string());
                }
                let wrapper = Self { handle: job };

                let mut info = JobObjectExtendedLimitInformation::default();
                info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

                let ok = SetInformationJobObject(
                    wrapper.handle,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&info as *const JobObjectExtendedLimitInformation).cast::<c_void>(),
                    std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                );
                if ok == 0 {
                    return Err("SetInformationJobObject(KILL_ON_JOB_CLOSE) failed".to_string());
                }

                let proc_handle = OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid);
                if proc_handle.is_null() {
                    return Err(format!("OpenProcess failed for sidecar PID {pid}"));
                }

                let assigned = AssignProcessToJobObject(wrapper.handle, proc_handle);
                CloseHandle(proc_handle);
                if assigned == 0 {
                    return Err(format!("AssignProcessToJobObject failed for sidecar PID {pid}"));
                }

                Ok(wrapper)
            }
        }
    }
}

#[cfg(windows)]
mod win_rng {
    use super::c_void;

    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;

    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }

    pub fn fill_random_bytes(buf: &mut [u8]) -> bool {
        unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            ) == 0
        }
    }
}

/// Generates a random per-launch hex authentication token (64 hex chars / 256 bits).
fn generate_auth_token() -> String {
    let mut bytes = [0u8; 32];

    #[cfg(windows)]
    let filled = win_rng::fill_random_bytes(&mut bytes);

    #[cfg(not(windows))]
    let filled = std::fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut bytes))
        .is_ok();

    if !filled {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id();
        for (idx, chunk) in bytes.chunks_exact_mut(8).enumerate() {
            let state = RandomState::new();
            let mut hasher = state.build_hasher();
            hasher.write_u128(nanos);
            hasher.write_u32(pid);
            hasher.write_usize(idx);
            chunk.copy_from_slice(&hasher.finish().to_ne_bytes());
        }
    }

    let mut hex = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Managed Tauri state holding the resolved loopback backend URL, auth token, and optional sidecar child handle.
pub struct BackendState {
    pub backend_url: String,
    pub auth_token: Option<String>,
    pub sidecar_port: Option<u16>,
    pub sidecar_exited: Option<Arc<AtomicBool>>,
    pub child: Mutex<Option<CommandChild>>,
    #[cfg(windows)]
    job_object: Mutex<Option<win_job::WinJobObject>>,
}

/// Returns the active loopback backend base URL (e.g. `http://127.0.0.1:54321`) to the frontend.
#[tauri::command]
fn get_backend_url(state: tauri::State<'_, BackendState>) -> String {
    state.backend_url.clone()
}

/// Returns the random per-launch `BRIEFLOCAL_AUTH_TOKEN` for authenticating desktop API requests.
#[tauri::command]
fn get_backend_token(state: tauri::State<'_, BackendState>) -> Option<String> {
    state.auth_token.clone()
}

/// Enforces that any configured backend URL uses `http://` and stays strictly on loopback
/// (`127.0.0.1`, `localhost`, `[::1]`) with proper scheme + authority/host parsing.
fn validate_loopback_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err("BRIEFLOCAL_BACKEND_URL must not be empty".to_string());
    }

    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(format!(
            "Refusing malformed BRIEFLOCAL_BACKEND_URL with whitespace/control chars: '{trimmed}'"
        ));
    }

    let Some((scheme, after_scheme)) = trimmed.split_once("://") else {
        return Err(format!(
            "Refusing BRIEFLOCAL_BACKEND_URL without valid scheme: '{trimmed}'"
        ));
    };

    if !scheme.eq_ignore_ascii_case("http") {
        return Err(format!(
            "Refusing non-http BRIEFLOCAL_BACKEND_URL scheme '{scheme}': '{trimmed}'"
        ));
    }

    if after_scheme.contains('?') || after_scheme.contains('#') || after_scheme.contains('\\') {
        return Err(format!(
            "Refusing BRIEFLOCAL_BACKEND_URL with query, fragment, or backslash: '{trimmed}'"
        ));
    }

    let authority = match after_scheme.find('/') {
        Some(idx) => &after_scheme[..idx],
        None => after_scheme,
    };

    if authority.is_empty() || authority.contains('@') {
        return Err(format!(
            "Refusing BRIEFLOCAL_BACKEND_URL with empty authority or userinfo '@': '{trimmed}'"
        ));
    }

    let (host, port_opt) = if authority.starts_with('[') {
        let Some(end_bracket) = authority.find(']') else {
            return Err(format!(
                "Refusing BRIEFLOCAL_BACKEND_URL with unclosed IPv6 literal: '{trimmed}'"
            ));
        };
        let host = &authority[..=end_bracket];
        let rest = &authority[end_bracket + 1..];
        let port = if rest.is_empty() {
            None
        } else if let Some(p) = rest.strip_prefix(':') {
            Some(p)
        } else {
            return Err(format!(
                "Refusing malformed IPv6 authority in BRIEFLOCAL_BACKEND_URL: '{trimmed}'"
            ));
        };
        (host, port)
    } else {
        let mut parts = authority.split(':');
        let host = parts.next().unwrap_or("");
        let port = parts.next();
        if parts.next().is_some() {
            return Err(format!(
                "Refusing malformed authority in BRIEFLOCAL_BACKEND_URL: '{trimmed}'"
            ));
        }
        (host, port)
    };

    if let Some(port_str) = port_opt {
        if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!(
                "Refusing non-numeric port in BRIEFLOCAL_BACKEND_URL: '{trimmed}'"
            ));
        }
        let parsed_port = port_str.parse::<u16>().map_err(|_| {
            format!("Refusing out-of-range port in BRIEFLOCAL_BACKEND_URL: '{trimmed}'")
        })?;
        if parsed_port == 0 {
            return Err(format!(
                "Refusing port 0 in BRIEFLOCAL_BACKEND_URL: '{trimmed}'"
            ));
        }
    }

    let host_lower = host.to_ascii_lowercase();
    let is_loopback = matches!(host_lower.as_str(), "127.0.0.1" | "localhost" | "[::1]");

    if !is_loopback {
        return Err(format!(
            "Refusing non-loopback BRIEFLOCAL_BACKEND_URL: '{trimmed}'. BriefLocal is strictly offline/loopback."
        ));
    }

    Ok(trimmed.to_string())
}

/// Reserves an ephemeral free TCP port on `127.0.0.1`.
fn reserve_ephemeral_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Failed to bind ephemeral loopback TCP port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed to inspect ephemeral loopback address: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

/// Resolves persistent user data directory (`%APPDATA%\BriefLocal` on Windows) and ensures it exists.
fn resolve_data_dir(app: &tauri::App) -> Result<PathBuf, String> {
    let app_data = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Failed to resolve Tauri app_data_dir: {e}"))?;

    let data_dir = match app_data.parent() {
        Some(parent) => parent.join("BriefLocal"),
        None => app_data,
    };

    std::fs::create_dir_all(&data_dir).map_err(|e| {
        format!(
            "Failed to create BriefLocal data directory '{}': {e}",
            data_dir.display()
        )
    })?;

    Ok(data_dir)
}

/// Sends a lightweight loopback TCP HTTP GET `/api/health` request.
/// Uses a short connect timeout (300ms) and a 6s read timeout so `/api/health`
/// still succeeds when local Ollama is stopped and takes 1–5s to report unreachable.
fn probe_health_once(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let connect_timeout = Duration::from_millis(HEALTH_CONNECT_TIMEOUT_MS as u64);
    let io_timeout = Duration::from_millis(HEALTH_READ_TIMEOUT_MS);

    let mut stream = match TcpStream::connect_timeout(&addr, connect_timeout) {
        Ok(s) => s,
        Err(_) => return false,
    };

    let _ = stream.set_read_timeout(Some(io_timeout));
    let _ = stream.set_write_timeout(Some(io_timeout));

    let req = format!(
        "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }

    let mut buf = [0u8; 256];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return false,
    };

    let head = String::from_utf8_lossy(&buf[..n]);
    head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
}

/// Sends `POST /api/internal/shutdown` with `X-BriefLocal-Token` so PyInstaller cleans `_MEI*`.
fn request_graceful_shutdown(port: u16, auth_token: &str) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let timeout = Duration::from_millis(500);
    let mut stream = match TcpStream::connect_timeout(&addr, timeout) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let req = format!(
        "POST /api/internal/shutdown HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-BriefLocal-Token: {auth_token}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }

    let mut buf = [0u8; 256];
    match stream.read(&mut buf) {
        Ok(n) if n > 0 => {
            let head = String::from_utf8_lossy(&buf[..n]);
            head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
        }
        _ => false,
    }
}

/// Polls `/api/health` on `127.0.0.1:<port>` until ready, timeout, or early sidecar exit.
fn wait_for_health(port: u16, exited_early: &AtomicBool, timeout: Duration) -> Result<(), String> {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if exited_early.load(Ordering::SeqCst) {
            return Err("BriefLocal backend sidecar terminated before becoming healthy.".to_string());
        }
        if probe_health_once(port) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(HEALTH_POLL_INTERVAL_MS));
    }

    Err(format!(
        "Timed out after {}s waiting for BriefLocal backend sidecar at http://127.0.0.1:{port}/api/health",
        timeout.as_secs()
    ))
}

/// Terminates a spawned sidecar process cleanly (killing the full process tree on Windows for PyInstaller `--onefile`).
fn terminate_child(child: CommandChild) {
    #[cfg(windows)]
    {
        let pid = child.pid();
        let _ = std::process::Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(CREATE_NO_WINDOW)
            .status();
    }

    let _ = child.kill();
}

/// Idempotently shuts down the managed sidecar child process gracefully first, then falls back to `taskkill /T /F`.
fn kill_sidecar(app_handle: &tauri::AppHandle) {
    if let Some(state) = app_handle.try_state::<BackendState>() {
        let child_opt = state.child.lock().ok().and_then(|mut guard| guard.take());
        if let Some(child) = child_opt {
            let mut exited_cleanly = false;
            if let (Some(port), Some(token)) = (state.sidecar_port, state.auth_token.as_deref()) {
                if request_graceful_shutdown(port, token) {
                    let deadline = Instant::now() + Duration::from_millis(GRACEFUL_SHUTDOWN_WAIT_MS);
                    while Instant::now() < deadline {
                        if state
                            .sidecar_exited
                            .as_ref()
                            .is_some_and(|flag| flag.load(Ordering::SeqCst))
                        {
                            exited_cleanly = true;
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(GRACEFUL_SHUTDOWN_POLL_MS));
                    }
                }
            }

            if !exited_cleanly {
                terminate_child(child);
            }
        }

        #[cfg(windows)]
        if let Ok(mut job_guard) = state.job_object.lock() {
            let _ = job_guard.take();
        }
    }
}

/// Starts the bundled `brieflocal-backend` sidecar on an ephemeral loopback port.
fn start_sidecar_backend(app: &tauri::App) -> Result<BackendState, String> {
    let port = reserve_ephemeral_port()?;
    let data_dir = resolve_data_dir(app)?;
    let data_dir_str = data_dir.to_string_lossy().to_string();
    let port_str = port.to_string();
    let parent_pid_str = std::process::id().to_string();
    let auth_token = generate_auth_token();

    let sidecar_cmd = app
        .shell()
        .sidecar("brieflocal-backend")
        .map_err(|e| format!("Failed to locate brieflocal-backend sidecar: {e}"))?
        .env("BRIEFLOCAL_AUTH_TOKEN", &auth_token)
        .args([
            "--host",
            "127.0.0.1",
            "--port",
            &port_str,
            "--data-dir",
            &data_dir_str,
            "--parent-pid",
            &parent_pid_str,
        ]);

    let (mut rx, child) = sidecar_cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn brieflocal-backend sidecar: {e}"))?;

    #[cfg(windows)]
    let job_object = match win_job::WinJobObject::create_and_assign(child.pid()) {
        Ok(job) => Some(job),
        Err(err) => {
            eprintln!("[sidecar warning] Windows Job Object assignment skipped: {err}");
            None
        }
    };

    let exited_early = Arc::new(AtomicBool::new(false));
    let exited_flag = Arc::clone(&exited_early);

    // Drain stdout/stderr asynchronously so Windows pipe buffers never block the sidecar.
    tauri::async_runtime::spawn(async move {
        while let Some(event) = rx.recv().await {
            match event {
                CommandEvent::Stdout(line) => {
                    if cfg!(debug_assertions) {
                        let text = String::from_utf8_lossy(&line);
                        eprintln!("[sidecar stdout] {}", text.trim_end());
                    }
                }
                CommandEvent::Stderr(line) => {
                    let text = String::from_utf8_lossy(&line);
                    eprintln!("[sidecar stderr] {}", text.trim_end());
                }
                CommandEvent::Error(err) => {
                    eprintln!("[sidecar error] {err}");
                    exited_flag.store(true, Ordering::SeqCst);
                }
                CommandEvent::Terminated(payload) => {
                    eprintln!(
                        "[sidecar exited] code={:?} signal={:?}",
                        payload.code, payload.signal
                    );
                    exited_flag.store(true, Ordering::SeqCst);
                }
                _ => {}
            }
        }
    });

    if let Err(err) = wait_for_health(
        port,
        &exited_early,
        Duration::from_secs(HEALTH_POLL_TIMEOUT_SECS),
    ) {
        terminate_child(child);
        return Err(err);
    }

    Ok(BackendState {
        backend_url: format!("http://127.0.0.1:{port}"),
        auth_token: Some(auth_token),
        sidecar_port: Some(port),
        sidecar_exited: Some(exited_early),
        child: Mutex::new(Some(child)),
        #[cfg(windows)]
        job_object: Mutex::new(job_object),
    })
}

fn env_auth_token() -> Option<String> {
    std::env::var("BRIEFLOCAL_AUTH_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .setup(|app| {
            let state = if let Ok(env_url) = std::env::var("BRIEFLOCAL_BACKEND_URL") {
                if !env_url.trim().is_empty() {
                    let validated = validate_loopback_url(&env_url)?;
                    BackendState {
                        backend_url: validated,
                        auth_token: env_auth_token(),
                        sidecar_port: None,
                        sidecar_exited: None,
                        child: Mutex::new(None),
                        #[cfg(windows)]
                        job_object: Mutex::new(None),
                    }
                } else {
                    start_sidecar_backend(app)?
                }
            } else if cfg!(debug_assertions)
                && std::env::var("BRIEFLOCAL_USE_SIDECAR").ok().as_deref() != Some("1")
            {
                // Fast developer loop: connect to local `uv run` FastAPI server without building PyInstaller.
                BackendState {
                    backend_url: DEFAULT_DEV_BACKEND_URL.to_string(),
                    auth_token: env_auth_token(),
                    sidecar_port: None,
                    sidecar_exited: None,
                    child: Mutex::new(None),
                    #[cfg(windows)]
                    job_object: Mutex::new(None),
                }
            } else {
                start_sidecar_backend(app)?
            };

            app.manage(state);
            Ok(())
        })
        .on_window_event(|window, event| {
            if matches!(event, WindowEvent::Destroyed) {
                kill_sidecar(window.app_handle());
            }
        })
        .invoke_handler(tauri::generate_handler![get_backend_url, get_backend_token])
        .build(tauri::generate_context!())
        .expect("error while building BriefLocal desktop application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit) {
            kill_sidecar(app_handle);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_loopback_urls() {
        assert_eq!(
            validate_loopback_url("http://127.0.0.1:8000/").unwrap(),
            "http://127.0.0.1:8000"
        );
        assert_eq!(
            validate_loopback_url("http://localhost:54321").unwrap(),
            "http://localhost:54321"
        );
        assert_eq!(
            validate_loopback_url("http://[::1]:8000").unwrap(),
            "http://[::1]:8000"
        );
        assert_eq!(
            validate_loopback_url("http://127.0.0.1").unwrap(),
            "http://127.0.0.1"
        );
    }

    #[test]
    fn rejects_remote_and_userinfo_attack_urls() {
        assert!(validate_loopback_url("https://example.com").is_err());
        assert!(validate_loopback_url("http://192.168.1.50:8000").is_err());
        assert!(validate_loopback_url("http://127.0.0.1.evil.com").is_err());
        assert!(validate_loopback_url("http://127.0.0.1:80@evil.com").is_err());
        assert!(validate_loopback_url("http://localhost@evil.com:8000").is_err());
        assert!(validate_loopback_url("http://[::1]:8000@evil.com").is_err());
        assert!(validate_loopback_url("http://127.0.0.1:0").is_err());
        assert!(validate_loopback_url("http://127.0.0.1:70000").is_err());
        assert!(validate_loopback_url("http://127.0.0.1:abc").is_err());
        assert!(validate_loopback_url("http://127.0.0.1:8000?foo=bar").is_err());
        assert!(validate_loopback_url("").is_err());
    }

    #[test]
    fn generates_distinct_random_hex_tokens() {
        let t1 = generate_auth_token();
        let t2 = generate_auth_token();
        assert!(t1.len() >= 32);
        assert!(t1.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(t1, t2);
    }

    #[test]
    fn reserves_valid_ephemeral_port() {
        let port = reserve_ephemeral_port().expect("ephemeral port should bind");
        assert!(port > 0);
    }
}
