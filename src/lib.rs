//! coyote — bare-metal language for sovereign computation.
//!
//! source → AST → typed HIR (shape solving) → MIL text → mil_infer → HWX → ANE.
//! No pointers, no aliasing, tensors are values. Everything that parses
//! typechecks; everything that typechecks lowers.

pub mod ast;
pub mod backend;
pub mod cli;
pub mod eval;
pub mod hostck;
pub mod inspect;
pub mod inspect_fmt;
pub mod lexer;
pub mod lower;
pub mod parser;
pub mod quantum;
pub mod repl;
pub mod rev_lower;
pub mod revck;
pub mod typeck;
pub mod vm;
pub mod wasm;
pub mod weights;

#[derive(Debug, Clone)]
pub struct Diag {
    pub msg: String,
    pub line: usize,
    pub col: usize,
}

impl std::fmt::Display for Diag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}: {}", self.line, self.col, self.msg)
    }
}

pub type CResult<T> = Result<T, Diag>;

pub fn diag<T>(msg: impl Into<String>, line: usize, col: usize) -> CResult<T> {
    Err(Diag {
        msg: msg.into(),
        line,
        col,
    })
}

// ------------------------------------------------ Rust Session & Build API

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::path::Path;
use std::rc::Rc;

/// Emit a checked `TProgram` to `dir` (`net.mil`, weight blobs,
/// `coyote_build.json`, and `coyote_plan.txt`), using the `CYPLAN1`
/// warm-cache sidecar unless `rebuild` is true.
pub fn emit_program(
    src: &str,
    p: &typeck::TProgram,
    dir: &Path,
    rebuild: bool,
) -> Result<lower::MilOut, String> {
    use ast::DType;
    use typeck::CTy;
    let src_sha = lower::sha256_hex(src.as_bytes());
    let cache = dir.join("coyote_plan.txt");
    if !rebuild {
        if let Ok(text) = std::fs::read_to_string(&cache) {
            if let Some(out) = parse_plan_cache(&text, &src_sha) {
                if dir.join("net.mil").exists() {
                    return Ok(out);
                }
            }
        }
    }
    let out = lower::lower(p, dir.to_str().unwrap_or("."), &src_sha).map_err(|d| d.to_string())?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for (fname, bytes) in &out.blobs {
        std::fs::write(dir.join(fname), bytes).map_err(|e| format!("{fname}: {e}"))?;
    }
    std::fs::write(dir.join("net.mil"), &out.mil).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("coyote_build.json"), &out.manifest).map_err(|e| e.to_string())?;
    let dt_ch = |d: &DType| match d {
        DType::F16 => "f16",
        DType::F32 => "f32",
        DType::I32 => "i32",
        DType::I64 => "i64",
        DType::Q4 => "q4",
    };
    let dims_s = |t: &CTy| {
        t.dims
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    let mut pl = format!("CYPLAN1\nsrc_sha {src_sha}\nmil_sha {}\n", out.mil_sha);
    for (n, t, contig) in &out.inputs {
        pl.push_str(&format!(
            "input {n} {} {} {}\n",
            dt_ch(&t.dt),
            dims_s(t),
            *contig as u8
        ));
    }
    for (pn, port, t, s) in &out.trainable {
        pl.push_str(&format!(
            "trainable {pn} {port} {} {} {}\n",
            dt_ch(&t.dt),
            dims_s(t),
            s.as_deref().unwrap_or("-")
        ));
    }
    for (pn, mn, t) in &out.param_outs {
        pl.push_str(&format!(
            "param_out {pn} {mn} {} {}\n",
            dt_ch(&t.dt),
            dims_s(t)
        ));
    }
    for (pn, lr) in &out.adam_lrs {
        pl.push_str(&format!("adam_lr {pn} {lr}\n"));
    }
    for (k, port, t) in &out.states {
        pl.push_str(&format!(
            "state {k} {port} {} {}\n",
            dt_ch(&t.dt),
            dims_s(t)
        ));
    }
    for (port, mn, t) in &out.state_outs {
        pl.push_str(&format!(
            "state_out {port} {mn} {} {}\n",
            dt_ch(&t.dt),
            dims_s(t)
        ));
    }
    pl.push_str(&format!(
        "output {} {} {}\n",
        out.output.0,
        dt_ch(&out.output.1.dt),
        dims_s(&out.output.1)
    ));
    std::fs::write(&cache, pl).map_err(|e| e.to_string())?;
    Ok(out)
}

fn parse_plan_cache(text: &str, src_sha: &str) -> Option<lower::MilOut> {
    use ast::DType;
    use typeck::CTy;
    let mut lines = text.lines();
    if lines.next()? != "CYPLAN1" {
        return None;
    }
    if lines.next()?.strip_prefix("src_sha ")? != src_sha {
        return None;
    }
    let mil_sha = lines.next()?.strip_prefix("mil_sha ")?.to_string();
    let rd_ty = |dt: &str, ds: &str| -> Option<CTy> {
        Some(CTy {
            dt: DType::parse(dt)?,
            dims: ds
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|d| d.parse().ok())
                .collect::<Option<Vec<i64>>>()?,
        })
    };
    let (mut inputs, mut trainable, mut param_outs) = (Vec::new(), Vec::new(), Vec::new());
    let mut adam_lrs = Vec::new();
    let (mut states, mut state_outs) = (Vec::new(), Vec::new());
    let mut output = None;
    for l in lines {
        let f: Vec<&str> = l.split_whitespace().collect();
        match f.first().copied() {
            Some("input") if f.len() >= 5 => {
                inputs.push((f[1].into(), rd_ty(f[2], f[3])?, f[4] == "1"));
            }
            Some("trainable") if f.len() >= 6 => {
                let src = (f[5] != "-").then(|| f[5].to_string());
                trainable.push((f[1].into(), f[2].into(), rd_ty(f[3], f[4])?, src));
            }
            Some("param_out") if f.len() >= 5 => {
                param_outs.push((f[1].into(), f[2].into(), rd_ty(f[3], f[4])?));
            }
            Some("adam_lr") if f.len() >= 3 => {
                adam_lrs.push((f[1].into(), f[2].parse().ok()?));
            }
            Some("state") if f.len() >= 5 => {
                states.push((f[1].into(), f[2].into(), rd_ty(f[3], f[4])?));
            }
            Some("state_out") if f.len() >= 5 => {
                state_outs.push((f[1].into(), f[2].into(), rd_ty(f[3], f[4])?));
            }
            Some("output") if f.len() >= 4 => {
                output = Some((f[1].to_string(), rd_ty(f[2], f[3])?));
            }
            _ => {}
        }
    }
    Some(lower::MilOut {
        mil: String::new(),
        blobs: Vec::new(),
        inputs,
        trainable,
        param_outs,
        adam_lrs,
        states,
        state_outs,
        output: output?,
        manifest: String::new(),
        mil_sha,
    })
}

/// Compile a `.cy` source string directly into a standalone WebAssembly
/// (`\0asm`) binary targeting Bad Apple's `WasmCage` ABI.
pub fn compile_to_wasm(src: &str) -> Result<Vec<u8>, String> {
    let ast = parser::parse(src).map_err(|d| d.to_string())?;
    let checked = typeck::check_all(&ast).map_err(|d| d.to_string())?;
    let host = checked
        .host
        .as_ref()
        .ok_or_else(|| "no `host fn` stratum to compile to wasm".to_string())?;
    wasm::emit_wasm(host)
}

/// Parse, typecheck, compile all tensor `fn`s, and return a ready-to-run
/// [`vm::Vm`] for an organism `.cy` file.
pub fn load_vm(
    file: &Path,
    out_dir: &Path,
    use_cpu: bool,
    rebuild: bool,
    quiet: bool,
) -> Result<vm::Vm, String> {
    let (src, ast) = parser::parse_file(file).map_err(|d| d.to_string())?;
    if !quiet {
        eprintln!("parse done — typecheck start");
    }
    let checked = typeck::check_all(&ast).map_err(|d| d.to_string())?;
    if !quiet {
        eprintln!("typeck done — {} programs", checked.ane.len());
    }
    let host = checked
        .host
        .as_ref()
        .ok_or_else(|| format!("{}: no host stratum declared", file.display()))?;
    let mut progs = Vec::new();
    for (name, tp) in &checked.ane {
        let dir2 = out_dir.join(name);
        let t0 = std::time::Instant::now();
        if tp.site != ast::Site::Local {
            // remote-site strata — `mesh fn` / `pcc fn` emit a dispatch
            // manifest and load a wire-dispatching executor.
            let se = backend::site_backend_for(tp.site)?;
            let out = se.emit(&src, name, tp, &dir2)?;
            let backend = if use_cpu {
                vm::ProgBackend::Cpu(tp.clone())
            } else {
                let rt = se
                    .load(tp, name, &out, &dir2)
                    .map_err(|e| format!("site load ({name}): {e}"))?;
                if !quiet {
                    println!(
                        "✓ {name} — {} site  (emit {:.1}s)",
                        tp.site.name(),
                        t0.elapsed().as_secs_f64()
                    );
                }
                vm::ProgBackend::Ext(rt)
            };
            progs.push(vm::AneProg {
                name: name.clone(),
                backend,
                ins: out.inputs,
                trainable: out
                    .trainable
                    .into_iter()
                    .map(|(p, port, ty, _)| (p, port, ty))
                    .collect(),
                states: out.states,
                param_outs: out.param_outs,
                adam_lrs: Vec::new(),
                state_outs: out.state_outs,
                output: out.output,
            });
            continue;
        }
        if tp.target != ast::Target::Ane {
            let be = backend::backend_for(tp.target)?;
            if !quiet {
                eprintln!("emit {name} start");
            }
            let out = be.emit(&src, name, tp, &dir2)?;
            if !quiet {
                eprintln!("emit {name} done ({:.1}s)", t0.elapsed().as_secs_f64());
            }
            // CYO_GPU_RESIDENT=N bounds simultaneously-materialized gpu
            // executors — load (Metal compile + buffer alloc) defers to
            // first dispatch and the VM evicts LRU under pressure, so a
            // model with more gpu programs than fit in device memory
            // still trains. Params persist in the backend arena.
            let lazy = tp.target == ast::Target::Gpu
                && std::env::var("CYO_GPU_RESIDENT")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(0)
                    > 0;
            // plan fields cloned up front so the lazy path can move the
            // whole emit payload into its reload closure — emit runs
            // once per program per `run`, not once per eviction cycle.
            let prog_ins = out.inputs.clone();
            let prog_trainable: Vec<(String, String, typeck::CTy)> = out
                .trainable
                .iter()
                .map(|(p, port, ty, _)| (p.clone(), port.clone(), ty.clone()))
                .collect();
            let prog_states = out.states.clone();
            let prog_param_outs = out.param_outs.clone();
            let prog_state_outs = out.state_outs.clone();
            let prog_output = out.output.clone();
            let backend = if use_cpu {
                vm::ProgBackend::Cpu(tp.clone())
            } else if lazy {
                let be2 = be.clone();
                let tp2 = tp.clone();
                let name2 = name.clone();
                let dir3 = dir2.clone();
                let mut emit_slot = Some(out);
                let rt = backend::LazyExec::new(move || {
                    let e = emit_slot
                        .take()
                        .ok_or_else(|| "gpu emit payload consumed".to_string())?;
                    let r = be2.load(&tp2, &name2, &e, &dir3);
                    emit_slot = Some(e);
                    r
                });
                vm::ProgBackend::Ext(Box::new(rt))
            } else {
                let rt = be
                    .load(tp, name, &out, &dir2)
                    .map_err(|e| format!("ext load ({name}): {e}"))?;
                if !quiet {
                    println!(
                        "✓ {name} — {} backend  (emit {:.1}s)",
                        tp.target.name(),
                        t0.elapsed().as_secs_f64()
                    );
                }
                vm::ProgBackend::Ext(rt)
            };
            progs.push(vm::AneProg {
                name: name.clone(),
                backend,
                ins: prog_ins,
                trainable: prog_trainable,
                states: prog_states,
                param_outs: prog_param_outs,
                adam_lrs: Vec::new(),
                state_outs: prog_state_outs,
                output: prog_output,
            });
            continue;
        }
        let out = emit_program(&src, tp, &dir2, rebuild)?;
        let t_emit = t0.elapsed();
        let backend = if use_cpu {
            if !quiet {
                println!(
                    "✓ {name} — cpu backend  (emit {:.1}s)",
                    t_emit.as_secs_f64()
                );
            }
            vm::ProgBackend::Cpu(tp.clone())
        } else {
            let plan = mil_infer::graph::compile_graph(
                dir2.join("net.mil").to_str().unwrap(),
                dir2.to_str().unwrap(),
            )
            .map_err(|e| format!("compile_graph ({name}): {e}"))?;
            if !quiet {
                println!(
                    "✓ {name} — {} program nodes  (emit {:.1}s, compile {:.1}s)",
                    plan.nodes.len(),
                    t_emit.as_secs_f64(),
                    t0.elapsed().as_secs_f64() - t_emit.as_secs_f64()
                );
            }
            let rt = mil_infer::graph::GraphRuntime::load(plan)
                .map_err(|e| format!("runtime load ({name}): {e}"))?;
            vm::ProgBackend::Ane(rt)
        };
        progs.push(vm::AneProg {
            name: name.clone(),
            backend,
            ins: out.inputs,
            trainable: out
                .trainable
                .into_iter()
                .map(|(p, port, ty, _)| (p, port, ty))
                .collect(),
            states: out.states,
            param_outs: out.param_outs,
            adam_lrs: out.adam_lrs,
            state_outs: out.state_outs,
            output: out.output,
        });
    }
    let src_sha = lower::sha256_hex(src.as_bytes());
    vm::Vm::new(host, progs, &src_sha)
}

/// One-line hint for an ANE program-load failure. coyote emits ANE binaries
/// for the M4's Neural Engine (h16); other ANE generations reject them at
/// load with `Program load failure (0x170004)`, which says nothing about why.
pub fn ane_error_hint(err: &str) -> Option<String> {
    if !err.contains("Program load failure (0x170004)") {
        return None;
    }
    let chip = std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "this Mac".to_string());
    Some(format!(
        "hint: the Neural Engine on {chip} refused the program binary. coyote's ANE \
         binaries target the M4 Neural Engine (h16); other ANE generations can't load \
         them. `--cpu` runs the CPU reference evaluator instead."
    ))
}

// ------------------------------------------------ C / Swift FFI (`cdylib`)

thread_local! {
    static LAST_ERR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_err(e: impl Into<String>) {
    let s = CString::new(e.into().replace('\0', " ")).unwrap_or_default();
    LAST_ERR.with(|slot| *slot.borrow_mut() = s);
}

fn c_str<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(p) }.to_str().ok()
    }
}

/// Last error message on the current thread (valid until the next FFI error).
#[no_mangle]
pub extern "C" fn coyote_last_error() -> *const c_char {
    LAST_ERR.with(|slot| slot.borrow().as_ptr())
}

/// Compile and load a `.cy` organism into an opaque `Vm` handle.
/// Returns NULL on error (inspect `coyote_last_error()`).
#[no_mangle]
pub extern "C" fn coyote_open(
    cy_path: *const c_char,
    out_dir: *const c_char,
    use_cpu: bool,
) -> *mut vm::Vm {
    let Some(path) = c_str(cy_path) else {
        set_err("coyote_open: null cy_path");
        return std::ptr::null_mut();
    };
    let dir = c_str(out_dir).unwrap_or("/tmp/coyote_ffi");
    match load_vm(Path::new(path), Path::new(dir), use_cpu, false, true) {
        Ok(v) => Box::into_raw(Box::new(v)),
        Err(e) => {
            set_err(e);
            std::ptr::null_mut()
        }
    }
}

/// Free a `Vm` handle opened by `coyote_open`.
#[no_mangle]
pub extern "C" fn coyote_close(vm: *mut vm::Vm) {
    if !vm.is_null() {
        unsafe {
            drop(Box::from_raw(vm));
        }
    }
}

/// Bind a 2-arg `(i64, i64) -> i64` C/Swift function (`@_cdecl`) to an
/// `extern fn` declared in the `.cy` file.
#[no_mangle]
pub extern "C" fn coyote_bind_extern_i64(
    vm: *mut vm::Vm,
    name: *const c_char,
    cb: extern "C" fn(i64, i64) -> i64,
) -> bool {
    let (Some(vm), Some(name)) = (unsafe { vm.as_mut() }, c_str(name)) else {
        return false;
    };
    vm.bind_extern(name, move |args| {
        let a = match args.first() {
            Some(vm::Val::I(i)) => *i,
            _ => 0,
        };
        let b = match args.get(1) {
            Some(vm::Val::I(i)) => *i,
            _ => 0,
        };
        Ok(vm::Val::I(cb(a, b)))
    });
    true
}

/// Bind a `(str) -> str` C/Swift callback (`cb(in_cstr, out_buf, cap) -> len`)
/// to an `extern fn` declared in the `.cy` file.
#[no_mangle]
pub extern "C" fn coyote_bind_extern_str(
    vm: *mut vm::Vm,
    name: *const c_char,
    cb: extern "C" fn(*const c_char, *mut c_char, usize) -> isize,
) -> bool {
    let (Some(vm), Some(name)) = (unsafe { vm.as_mut() }, c_str(name)) else {
        return false;
    };
    vm.bind_extern(name, move |args| {
        let s = match args.first() {
            Some(vm::Val::S(rc)) => rc.to_string(),
            _ => String::new(),
        };
        let cs = CString::new(s).unwrap_or_default();
        let mut buf = vec![0u8; 4096];
        let n = cb(cs.as_ptr(), buf.as_mut_ptr() as *mut c_char, buf.len());
        if n < 0 {
            return Err("extern str callback returned < 0".into());
        }
        let len = (n as usize).min(buf.len());
        let out = String::from_utf8_lossy(&buf[..len]).to_string();
        Ok(vm::Val::S(Rc::from(out.as_str())))
    });
    true
}

/// Run `host fn main()` and write its `i64` return value to `*out_val`.
#[no_mangle]
pub extern "C" fn coyote_run_main_i64(vm: *mut vm::Vm, out_val: *mut i64) -> bool {
    let Some(vm) = (unsafe { vm.as_mut() }) else {
        return false;
    };
    match vm.run_main() {
        Ok(v) => {
            if !out_val.is_null() {
                unsafe {
                    *out_val = match v {
                        vm::Val::I(i) => i,
                        _ => 0,
                    };
                }
            }
            true
        }
        Err(e) => {
            set_err(e);
            false
        }
    }
}

/// Call any `host fn` by name with `nargs` `i64` arguments and write its
/// `i64` result to `*out_val`.
#[no_mangle]
pub extern "C" fn coyote_call_i64(
    vm: *mut vm::Vm,
    fn_name: *const c_char,
    args: *const i64,
    nargs: usize,
    out_val: *mut i64,
) -> bool {
    let (Some(vm), Some(fname)) = (unsafe { vm.as_mut() }, c_str(fn_name)) else {
        return false;
    };
    let slice = if args.is_null() || nargs == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(args, nargs) }
    };
    let vargs: Vec<vm::Val> = slice.iter().map(|&x| vm::Val::I(x)).collect();
    match vm.call_fn(fname, vargs) {
        Ok(v) => {
            if !out_val.is_null() {
                unsafe {
                    *out_val = match v {
                        vm::Val::I(i) => i,
                        _ => 0,
                    };
                }
            }
            true
        }
        Err(e) => {
            set_err(e);
            false
        }
    }
}

/// Call any `host fn` or `reflex` taking a single `str` argument and
/// write its stringified return value (e.g. `Reflex::Quarantine(...)`)
/// into `out_buf`. Returns byte length written, or `-1` on error.
#[no_mangle]
pub extern "C" fn coyote_call_str(
    vm: *mut vm::Vm,
    fn_name: *const c_char,
    arg: *const c_char,
    out_buf: *mut c_char,
    cap: usize,
) -> isize {
    let (Some(vm), Some(fname), Some(arg_s)) = (unsafe { vm.as_mut() }, c_str(fn_name), c_str(arg))
    else {
        return -1;
    };
    let vargs = vec![vm::Val::S(Rc::from(arg_s))];
    match vm.call_fn(fname, vargs) {
        Ok(v) => {
            let s = vm.stringify(&v);
            write_c_buf(&s, out_buf, cap)
        }
        Err(e) => {
            set_err(e);
            -1
        }
    }
}

/// Resume a migrated snapshot into `vm` and run to completion.
#[no_mangle]
pub extern "C" fn coyote_resume(
    vm: *mut vm::Vm,
    snap_path: *const c_char,
    out_val: *mut i64,
) -> bool {
    let (Some(vm), Some(path)) = (unsafe { vm.as_mut() }, c_str(snap_path)) else {
        return false;
    };
    if let Err(e) = vm.resume(path) {
        set_err(e);
        return false;
    }
    match vm.run_resumed() {
        Ok(v) => {
            if !out_val.is_null() {
                unsafe {
                    *out_val = match v {
                        vm::Val::I(i) => i,
                        _ => 0,
                    };
                }
            }
            true
        }
        Err(e) => {
            set_err(e);
            false
        }
    }
}

/// Number of hash-chained witness entries recorded by `vm`.
#[no_mangle]
pub extern "C" fn coyote_witness_count(vm: *const vm::Vm) -> usize {
    match unsafe { vm.as_ref() } {
        Some(vm) => vm.witness_log().len(),
        None => 0,
    }
}

/// Write the JSONL witness chain into `out_buf`. Returns byte length written.
#[no_mangle]
pub extern "C" fn coyote_witness_json(
    vm: *const vm::Vm,
    out_buf: *mut c_char,
    cap: usize,
) -> isize {
    let Some(vm) = (unsafe { vm.as_ref() }) else {
        return -1;
    };
    let mut wl = String::new();
    for w in vm.witness_log() {
        wl.push_str(&format!(
            "{{\"seq\":{},\"tag\":\"{}\",\"val\":\"{}\",\"hash\":\"{}\"}}\n",
            w.seq, w.tag, w.val, w.hash
        ));
    }
    write_c_buf(&wl, out_buf, cap)
}

fn write_c_buf(s: &str, out_buf: *mut c_char, cap: usize) -> isize {
    let bytes = s.as_bytes();
    if !out_buf.is_null() && cap > 0 {
        let n = bytes.len().min(cap - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, n);
            *out_buf.add(n) = 0;
        }
    }
    bytes.len() as isize
}

// ------------------------------------------------ `bad_apple_ane_*` Bridge ABI

use std::ffi::c_void;
use std::path::PathBuf;
use std::time::Instant;

struct BadAppleAneHandle {
    vm: vm::Vm,
    pos: usize,
    load_us: u64,
    prewarm_us: u64,
}

fn resolve_cy_model_path(raw: &str) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.extension().is_some_and(|e| e == "cy") && p.exists() {
        return p;
    }
    if let Ok(env_cy) = std::env::var("BADAPPLE_ANE_CY") {
        let ep = PathBuf::from(env_cy);
        if ep.exists() {
            return ep;
        }
    }
    if p.is_dir() {
        let cand = p.join("model.cy");
        if cand.exists() {
            return cand;
        }
    } else if let Some(parent) = p.parent() {
        let cand = parent.join("model.cy");
        if cand.exists() {
            return cand;
        }
    }
    PathBuf::from("/Users/savag3/coyote/examples/qwenorg.cy")
}

fn resolve_cy_out_dir(cy_path: &Path) -> PathBuf {
    let stem = cy_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("coyote_ane");
    let warm = PathBuf::from("/Users/savag3/coyote/out").join(stem);
    if warm.is_dir() {
        return warm;
    }
    std::env::temp_dir().join(format!("coyote_ane_{stem}"))
}

#[no_mangle]
pub extern "C" fn bad_apple_ane_create(path: *const c_char) -> *mut c_void {
    let Some(raw) = c_str(path) else {
        return std::ptr::null_mut();
    };
    let cy_path = resolve_cy_model_path(raw);
    let out_dir = resolve_cy_out_dir(&cy_path);
    let t0 = Instant::now();
    match load_vm(&cy_path, &out_dir, false, false, true) {
        Ok(vm) => {
            let load_us = t0.elapsed().as_micros() as u64;
            Box::into_raw(Box::new(BadAppleAneHandle {
                vm,
                pos: 0,
                load_us,
                prewarm_us: 0,
            })) as *mut c_void
        }
        Err(e) => {
            set_err(e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn bad_apple_ane_destroy(h: *mut c_void) {
    if !h.is_null() {
        unsafe {
            drop(Box::from_raw(h as *mut BadAppleAneHandle));
        }
    }
}

#[no_mangle]
pub extern "C" fn bad_apple_ane_predict_next(
    h: *mut c_void,
    tokens: *const i32,
    count: usize,
) -> i32 {
    if h.is_null() || tokens.is_null() || count == 0 {
        return -1;
    }
    let h = unsafe { &mut *(h as *mut BadAppleAneHandle) };
    let toks = unsafe { std::slice::from_raw_parts(tokens, count) };
    let mut last_tok = -1i32;
    for (i, &t) in toks.iter().enumerate() {
        if t < 0 {
            return -1;
        }
        let project = i + 1 == count;
        match h.vm.step_decoder_token(t as u32, h.pos, project) {
            Ok(Some(tok)) => {
                h.pos += 1;
                last_tok = tok as i32;
            }
            Ok(None) => {
                h.pos += 1;
            }
            Err(e) => {
                set_err(e);
                return -1;
            }
        }
    }
    last_tok
}

#[no_mangle]
pub extern "C" fn bad_apple_ane_prefill(h: *mut c_void, tokens: *const i32, count: i32) -> bool {
    if h.is_null() || tokens.is_null() || count <= 0 {
        return false;
    }
    let h = unsafe { &mut *(h as *mut BadAppleAneHandle) };
    let toks = unsafe { std::slice::from_raw_parts(tokens, count as usize) };
    for &t in toks {
        if t < 0 {
            return false;
        }
        if h.vm.step_decoder_token(t as u32, h.pos, false).is_err() {
            return false;
        }
        h.pos += 1;
    }
    true
}

#[no_mangle]
pub extern "C" fn bad_apple_ane_reset(h: *mut c_void) -> bool {
    if h.is_null() {
        return false;
    }
    let h = unsafe { &mut *(h as *mut BadAppleAneHandle) };
    h.vm.reset_states();
    h.pos = 0;
    true
}

#[no_mangle]
pub extern "C" fn bad_apple_ane_prewarm(h: *mut c_void) -> bool {
    if h.is_null() {
        return false;
    }
    let h = unsafe { &mut *(h as *mut BadAppleAneHandle) };
    let t0 = Instant::now();
    let ok = h.vm.step_decoder_token(0, 0, false).is_ok();
    h.vm.reset_states();
    h.pos = 0;
    h.prewarm_us = t0.elapsed().as_micros() as u64;
    ok
}

#[no_mangle]
pub extern "C" fn bad_apple_ane_placement_ratio(h: *mut c_void) -> f64 {
    if h.is_null() {
        -1.0
    } else {
        let h = unsafe { &*(h as *const BadAppleAneHandle) };
        if h.vm.is_ane() {
            1.0
        } else {
            0.0
        }
    }
}

#[no_mangle]
pub extern "C" fn bad_apple_ane_compute_units_raw_value(h: *mut c_void) -> i32 {
    if h.is_null() {
        -1
    } else {
        2
    }
}

#[no_mangle]
pub extern "C" fn bad_apple_ane_selection_latency_us(
    h: *mut c_void,
    load_us: *mut u64,
    prewarm_us: *mut u64,
) -> bool {
    if h.is_null() {
        return false;
    }
    let h = unsafe { &*(h as *const BadAppleAneHandle) };
    if !load_us.is_null() {
        unsafe { *load_us = h.load_us };
    }
    if !prewarm_us.is_null() {
        unsafe { *prewarm_us = h.prewarm_us };
    }
    true
}

#[no_mangle]
pub extern "C" fn bad_apple_coreml_placement_ratio(_path: *const c_char, _units: i32) -> f64 {
    1.0
}

#[no_mangle]
pub extern "C" fn bad_apple_ane_probe_shard(
    path: *const c_char,
    _units: i32,
    iterations: usize,
    avg_us: *mut u64,
) -> bool {
    if path.is_null() || iterations == 0 {
        return false;
    }
    let raw = bad_apple_ane_create(path);
    if raw.is_null() {
        return false;
    }
    let h = unsafe { &mut *(raw as *mut BadAppleAneHandle) };
    let t0 = Instant::now();
    for i in 0..iterations {
        if h.vm.step_decoder_token(0, i % 64, false).is_err() {
            bad_apple_ane_destroy(raw);
            return false;
        }
    }
    if !avg_us.is_null() {
        unsafe { *avg_us = (t0.elapsed().as_micros() as u64) / iterations as u64 };
    }
    bad_apple_ane_destroy(raw);
    true
}

#[no_mangle]
pub extern "C" fn bad_apple_ane_forward_hidden(
    h: *mut c_void,
    bytes: *const c_void,
    count: usize,
) -> i32 {
    if h.is_null() || bytes.is_null() || count == 0 {
        return -1;
    }
    let h = unsafe { &mut *(h as *mut BadAppleAneHandle) };
    let hidden = h.vm.decoder_hidden_size();
    let row_bytes = hidden * 2;
    if row_bytes == 0 || count % row_bytes != 0 {
        return -1;
    }
    let rows = count / row_bytes;
    let data = unsafe { std::slice::from_raw_parts(bytes as *const u8, count) };
    let mut last_tok = -1i32;
    for r in 0..rows {
        let slice = &data[r * row_bytes..(r + 1) * row_bytes];
        let row_f32: Vec<f32> = slice
            .chunks_exact(2)
            .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();
        match h.vm.step_decoder_hidden(&row_f32, h.pos, r + 1 == rows) {
            Ok(Some(tok)) => {
                h.pos += 1;
                last_tok = tok as i32;
            }
            Ok(None) => {
                h.pos += 1;
            }
            Err(_) => return -1,
        }
    }
    last_tok
}

#[no_mangle]
pub extern "C" fn bad_apple_ane_forward_hidden_multi(
    h: *mut c_void,
    bytes: *const c_void,
    count: usize,
    out_tokens: *mut i32,
    out_capacity: usize,
) -> i32 {
    if h.is_null() || bytes.is_null() || count == 0 || out_tokens.is_null() {
        return -1;
    }
    let h = unsafe { &mut *(h as *mut BadAppleAneHandle) };
    let hidden = h.vm.decoder_hidden_size();
    let row_bytes = hidden * 2;
    if row_bytes == 0 || count % row_bytes != 0 {
        return -1;
    }
    let rows = (count / row_bytes).min(out_capacity);
    let data = unsafe { std::slice::from_raw_parts(bytes as *const u8, count) };
    let out = unsafe { std::slice::from_raw_parts_mut(out_tokens, out_capacity) };
    for r in 0..rows {
        let slice = &data[r * row_bytes..(r + 1) * row_bytes];
        let row_f32: Vec<f32> = slice
            .chunks_exact(2)
            .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();
        match h.vm.step_decoder_hidden(&row_f32, h.pos, true) {
            Ok(Some(tok)) => {
                h.pos += 1;
                out[r] = tok as i32;
            }
            _ => return -1,
        }
    }
    rows as i32
}

#[no_mangle]
pub extern "C" fn bad_apple_ane_rewind(h: *mut c_void, position: i32) -> bool {
    if h.is_null() || position < 0 {
        return false;
    }
    let h = unsafe { &mut *(h as *mut BadAppleAneHandle) };
    let target = position as usize;
    if target > h.pos {
        return false;
    }
    h.vm.rewind_states(h.pos, target);
    h.pos = target;
    true
}

#[no_mangle]
pub extern "C" fn bad_apple_ane_position(h: *mut c_void) -> i32 {
    if h.is_null() {
        -1
    } else {
        let h = unsafe { &*(h as *const BadAppleAneHandle) };
        h.pos as i32
    }
}

#[cfg(test)]
mod plan_cache_tests {
    use super::*;

    #[test]
    fn plan_cache_preserves_every_dtype() {
        let plan = concat!(
            "CYPLAN1\n",
            "src_sha deadbeef\n",
            "mil_sha cafebabe\n",
            "input x i64 4 1\n",
            "state kv kv_k q4 8,8\n",
            "output y f32 4\n",
        );
        let out = parse_plan_cache(plan, "deadbeef").expect("cache should parse");
        assert_eq!(out.inputs[0].1.dt, ast::DType::I64);
        assert_eq!(out.states[0].2.dt, ast::DType::Q4);
        assert_eq!(out.output.1.dt, ast::DType::F32);
        assert!(parse_plan_cache(&plan.replace("i64", "bogus"), "deadbeef").is_none());
    }
}
