//! QBIT external miner.
//!
//! Searches nonces for a QBIT block header on the GPU (CUDA) and/or CPU.
//! Serialization and consensus stay in the node: this process is handed a
//! ready-made header prefix and only looks for a nonce, so it cannot produce a
//! block the node would reject.
//!
//! Line protocol on stdin/stdout:
//!   in   job <id> <prefix_hex> <target_hex> <nonce_start>
//!   in   exit
//!   out  found <id> <nonce>
//!   out  rate <hashes_per_second>
//!   out  log <text>

mod cuda;
mod keccak;

use keccak::{le_target, midstate, sha3_256, Midstate};
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const THREADS_PER_BLOCK: u32 = 256;
const CPU_CHUNK: u64 = 1 << 16;

struct Job {
    id: u64,
    ms: Midstate,
    target: [u64; 4],
}

struct Shared {
    generation: AtomicU64,
    job: Mutex<Option<Arc<Job>>>,
    next: AtomicU64,
    hashes: AtomicU64,
    reported: AtomicU64,
    stop: AtomicBool,
}

impl Shared {
    fn new() -> Self {
        Shared {
            generation: AtomicU64::new(0),
            job: Mutex::new(None),
            next: AtomicU64::new(0),
            hashes: AtomicU64::new(0),
            reported: AtomicU64::new(0),
            stop: AtomicBool::new(false),
        }
    }

    fn current(&self) -> (u64, Option<Arc<Job>>) {
        let g = self.generation.load(Ordering::Acquire);
        let j = self.job.lock().unwrap().clone();
        (g, j)
    }

    fn report(&self, generation: u64, job: &Job, nonce: u64) {
        if self
            .reported
            .compare_exchange(generation.saturating_sub(1), generation, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            emit(&format!("found {} {}", job.id, nonce));
        }
    }
}

fn emit(line: &str) {
    let out = std::io::stdout();
    let mut h = out.lock();
    let _ = writeln!(h, "{line}");
    let _ = h.flush();
}

fn parse_hex(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok())
        .collect()
}

fn target_words(hex: &str) -> Option<[u64; 4]> {
    let b = parse_hex(hex)?;
    if b.len() != 32 {
        return None;
    }
    let mut t = [0u64; 4];
    for i in 0..4 {
        t[i] = u64::from_be_bytes(b[i * 8..i * 8 + 8].try_into().unwrap());
    }
    Some(t)
}

/// Confirms the midstate shortcut agrees with a plain SHA3-256 of the whole
/// message, for prefix lengths around what QBIT headers actually produce.
fn selftest() -> Result<(), String> {
    let mut seed = 0x243f_6a88_85a3_08d3u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for len in [1usize, 135, 136, 137, 271, 400, 418, 422, 426, 430, 544] {
        let prefix: Vec<u8> = (0..len).map(|_| rnd() as u8).collect();
        let ms = match midstate(&prefix) {
            Some(m) => m,
            None => continue,
        };
        for _ in 0..8 {
            let nonce = rnd();
            let mut msg = prefix.clone();
            msg.extend_from_slice(&nonce.to_be_bytes());
            let want = sha3_256(&msg);
            let got = ms.hash(nonce);
            let mut gb = [0u8; 32];
            for i in 0..4 {
                gb[i * 8..i * 8 + 8].copy_from_slice(&got[i].to_be_bytes());
            }
            if gb != want {
                return Err(format!("midstate mismatch at prefix length {len}"));
            }
        }
    }
    Ok(())
}

fn cpu_worker(shared: Arc<Shared>) {
    let mut last_generation = 0u64;
    let mut local = 0u64;
    loop {
        if shared.stop.load(Ordering::Relaxed) {
            return;
        }
        let (generation, job) = shared.current();
        let job = match job {
            Some(j) => j,
            None => {
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
        };
        if generation != last_generation {
            last_generation = generation;
        }
        let start = shared.next.fetch_add(CPU_CHUNK, Ordering::Relaxed);
        let mut nonce = start;
        for _ in 0..CPU_CHUNK {
            let h = job.ms.hash(nonce);
            if h[0] <= job.target[0] && le_target(&h, &job.target) {
                shared.report(generation, &job, nonce);
                break;
            }
            nonce = nonce.wrapping_add(1);
        }
        local += CPU_CHUNK;
        if local >= CPU_CHUNK * 4 {
            shared.hashes.fetch_add(local, Ordering::Relaxed);
            local = 0;
        }
    }
}

fn gpu_worker(shared: Arc<Shared>, gpu: cuda::Gpu, blocks: u32, mut iters: u32) {
    let per_launch_target = Duration::from_millis(60);
    let mut last_generation = u64::MAX;
    if let Err(e) = gpu.bind() {
        emit(&format!("log gpu bind failed: {e}"));
        return;
    }
    loop {
        if shared.stop.load(Ordering::Relaxed) {
            return;
        }
        let (generation, job) = shared.current();
        let job = match job {
            Some(j) => j,
            None => {
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
        };
        if generation != last_generation {
            if let Err(e) = gpu.upload_state(&job.ms.st) {
                emit(&format!("log gpu upload failed: {e}"));
                return;
            }
            last_generation = generation;
        }
        let span = blocks as u64 * THREADS_PER_BLOCK as u64 * iters as u64;
        let base = shared.next.fetch_add(span, Ordering::Relaxed);
        let t0 = Instant::now();
        match gpu.search(&job.target, job.ms.lane, job.ms.shift, base, blocks, THREADS_PER_BLOCK, iters) {
            Ok(Some(nonce)) => shared.report(generation, &job, nonce),
            Ok(None) => {}
            Err(e) => {
                emit(&format!("log gpu error: {e}"));
                return;
            }
        }
        shared.hashes.fetch_add(span, Ordering::Relaxed);
        let el = t0.elapsed();
        if el < per_launch_target / 2 && iters < 1 << 16 {
            iters = (iters * 2).min(1 << 16);
        } else if el > per_launch_target * 2 && iters > 1 {
            iters /= 2;
        }
    }
}

struct Opts {
    device: String,
    cpu_threads: usize,
    gpu_blocks: u32,
    gpu_iters: u32,
    gpu_index: i32,
    bench: u64,
}

fn parse_opts() -> Opts {
    let mut o = Opts {
        device: "auto".into(),
        cpu_threads: usize::MAX,
        gpu_blocks: 0,
        gpu_iters: 8,
        gpu_index: 0,
        bench: 0,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let val = |i: usize| -> String { args.get(i + 1).cloned().unwrap_or_default() };
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--device" => {
                o.device = val(i);
                i += 1;
            }
            "--cpu-threads" => {
                o.cpu_threads = val(i).parse().unwrap_or(0);
                i += 1;
            }
            "--gpu-blocks" => {
                o.gpu_blocks = val(i).parse().unwrap_or(0);
                i += 1;
            }
            "--gpu-iters" => {
                o.gpu_iters = val(i).parse().unwrap_or(8);
                i += 1;
            }
            "--gpu-index" => {
                o.gpu_index = val(i).parse().unwrap_or(0);
                i += 1;
            }
            "--bench" => {
                o.bench = val(i).parse().unwrap_or(10);
                i += 1;
            }
            "--help" | "-h" => {
                println!(
                    "qbit-miner [--device auto|cpu|cuda] [--cpu-threads N] [--gpu-blocks N] \
                     [--gpu-iters N] [--gpu-index N] [--bench SECONDS]"
                );
                std::process::exit(0);
            }
            _ => {}
        }
        i += 1;
    }
    o
}

fn main() {
    let o = parse_opts();

    if let Err(e) = selftest() {
        emit(&format!("log SELFTEST FAILED: {e}"));
        std::process::exit(2);
    }
    emit("log selftest ok (midstate matches sha3-256)");

    let shared = Arc::new(Shared::new());
    let mut workers = Vec::new();

    let want_gpu = o.device == "auto" || o.device == "cuda" || o.device == "gpu";
    let mut gpu_on = false;
    if want_gpu {
        match cuda::Gpu::open(o.gpu_index) {
            Ok(g) => {
                let blocks = if o.gpu_blocks > 0 { o.gpu_blocks } else { g.sm_count * 16 };
                emit(&format!(
                    "log gpu: {} ({} SMs, {} MHz) -> {} blocks x {} threads",
                    g.name,
                    g.sm_count,
                    g.clock_khz / 1000,
                    blocks,
                    THREADS_PER_BLOCK
                ));
                let s = shared.clone();
                let iters = o.gpu_iters.max(1);
                workers.push(std::thread::spawn(move || gpu_worker(s, g, blocks, iters)));
                gpu_on = true;
            }
            Err(e) => {
                emit(&format!("log gpu unavailable: {e}"));
                if o.device == "cuda" || o.device == "gpu" {
                    std::process::exit(3);
                }
            }
        }
    }

    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let cpu_threads = if o.cpu_threads != usize::MAX {
        o.cpu_threads
    } else if gpu_on {
        // leave one core free to feed the GPU
        cores.saturating_sub(1)
    } else {
        cores
    };
    if cpu_threads > 0 {
        emit(&format!("log cpu: {cpu_threads} threads"));
        for _ in 0..cpu_threads {
            let s = shared.clone();
            workers.push(std::thread::spawn(move || cpu_worker(s)));
        }
    }

    if o.bench > 0 {
        // A synthetic header prefix the same size as a real one, and a target
        // nothing can beat, so the loop never stops early.
        let prefix: Vec<u8> = (0..426u32).map(|i| (i * 37 % 251) as u8).collect();
        let ms = midstate(&prefix).expect("prefix shape");
        *shared.job.lock().unwrap() = Some(Arc::new(Job { id: 0, ms, target: [0, 0, 0, 0] }));
        shared.next.store(1, Ordering::Relaxed);
        shared.generation.store(1, Ordering::Release);

        let t0 = Instant::now();
        let mut last = 0u64;
        let mut last_t = t0;
        while t0.elapsed().as_secs() < o.bench {
            std::thread::sleep(Duration::from_secs(1));
            let h = shared.hashes.load(Ordering::Relaxed);
            let dt = last_t.elapsed().as_secs_f64();
            last_t = Instant::now();
            emit(&format!("rate {:.0}", (h - last) as f64 / dt));
            last = h;
        }
        let total = shared.hashes.load(Ordering::Relaxed);
        emit(&format!(
            "log bench: {:.2} MH/s average over {}s ({} hashes)",
            total as f64 / t0.elapsed().as_secs_f64() / 1e6,
            o.bench,
            total
        ));
        shared.stop.store(true, Ordering::Relaxed);
        std::process::exit(0);
    }

    {
        let s = shared.clone();
        std::thread::spawn(move || {
            let mut last = 0u64;
            let mut last_t = Instant::now();
            loop {
                std::thread::sleep(Duration::from_secs(2));
                if s.stop.load(Ordering::Relaxed) {
                    return;
                }
                let h = s.hashes.load(Ordering::Relaxed);
                let dt = last_t.elapsed().as_secs_f64();
                last_t = Instant::now();
                if dt > 0.0 {
                    emit(&format!("rate {:.0}", (h - last) as f64 / dt));
                }
                last = h;
            }
        });
    }

    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let f: Vec<&str> = line.split_whitespace().collect();
        match f.as_slice() {
            ["job", id, prefix_hex, target_hex, nonce_start] => {
                let prefix = match parse_hex(prefix_hex) {
                    Some(p) => p,
                    None => {
                        emit("log bad prefix hex");
                        continue;
                    }
                };
                let target = match target_words(target_hex) {
                    Some(t) => t,
                    None => {
                        emit("log bad target hex");
                        continue;
                    }
                };
                let ms = match midstate(&prefix) {
                    Some(m) => m,
                    None => {
                        emit("log unsupported prefix length (nonce crosses a rate block)");
                        continue;
                    }
                };
                let job = Arc::new(Job {
                    id: id.parse().unwrap_or(0),
                    ms,
                    target,
                });
                let g = shared.generation.load(Ordering::Acquire) + 1;
                {
                    let mut slot = shared.job.lock().unwrap();
                    *slot = Some(job);
                    shared.next.store(nonce_start.parse().unwrap_or(0), Ordering::Relaxed);
                    shared.reported.store(g - 1, Ordering::SeqCst);
                    shared.generation.store(g, Ordering::Release);
                }
            }
            ["exit"] | ["quit"] => break,
            [] => {}
            _ => emit("log unknown command"),
        }
    }

    shared.stop.store(true, Ordering::Relaxed);
    std::process::exit(0);
}
