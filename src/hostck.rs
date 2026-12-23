//! hostck — the organism-stratum typechecker.
//!
//! Where the tensor stratum checks shapes, this stratum checks the
//! organism's constitution: sealed params cannot be named here at all
//! (the boundary is total, not a lint), `token` is the identity type
//! Bad Apple asked for — immutable, witnessed — and ANE programs are
//! first-class values of type `ane(args) -> ret`.

use crate::ast::*;
use crate::typeck::{CTy, Ck, TProgram};
use crate::{diag, CResult, Diag};
use std::collections::{HashMap, HashSet};

/// resolved host type.
#[derive(Debug, Clone, PartialEq)]
pub enum RTy {
    I64,
    U32,
    U64,
    I128,
    U128,
    F64,
    Bool,
    Str,
    Unit,
    Token,
    Dfa,
    Tensor(CTy),
    Vec(Box<RTy>),
    Map(Box<RTy>, Box<RTy>),
    Struct(u32),
    Enum(u32),
    /// `ane(args) -> ret` — a program value.
    AneFn(Vec<RTy>, Box<RTy>),
    /// `peer` — a treaty-bound handle to another organism.
    Peer,
    /// linear single qubit
    Qubit,
    /// linear fixed-width qubit register
    QReg(usize),
}

pub type StructDef = (String, Vec<(String, RTy)>);
pub type EnumDef = (String, Vec<(String, Vec<RTy>)>);

impl RTy {
    pub fn show(&self, structs: &[StructDef], enums: &[EnumDef]) -> String {
        match self {
            RTy::I64 => "i64".into(),
            RTy::U32 => "u32".into(),
            RTy::U64 => "u64".into(),
            RTy::I128 => "i128".into(),
            RTy::U128 => "u128".into(),
            RTy::F64 => "f64".into(),
            RTy::Bool => "bool".into(),
            RTy::Str => "str".into(),
            RTy::Unit => "unit".into(),
            RTy::Token => "token".into(),
            RTy::Dfa => "dfa".into(),
            RTy::Tensor(t) => t.show(),
            RTy::Vec(t) => format!("[{}]", t.show(structs, enums)),
            RTy::Map(k, v) => format!("{{{}: {}}}", k.show(structs, enums), v.show(structs, enums)),
            RTy::Struct(i) => structs[*i as usize].0.clone(),
            RTy::Enum(i) => enums[*i as usize].0.clone(),
            RTy::AneFn(a, r) => format!(
                "ane({}) -> {}",
                a.iter()
                    .map(|t| t.show(structs, enums))
                    .collect::<Vec<_>>()
                    .join(", "),
                r.show(structs, enums),
            ),
            RTy::Peer => "peer".into(),
            RTy::Qubit => "Qubit".into(),
            RTy::QReg(n) => format!("QReg<{n}>"),
        }
    }
}

/// native function table — indices are stable; vm.rs matches by index.
pub const NATIVE_NAMES: &[&str] = &[
    "print",         // (any...) -> unit — stdout
    "str",           // (any) -> str
    "len",           // (vec|str|tensor|map) -> i64
    "push",          // (vec<T>, T) -> unit
    "argmax",        // (f16[N]) -> i64
    "i64",           // (i64|f64|bool|token) -> i64
    "f64",           // (i64|f64) -> f64
    "onehot",        // (i64 i, i64 const n) -> f16[n]
    "causal",        // (i64 upto, i64 const n) -> f16[n]
    "rope_cos",      // (i64 pos, i64 const d) -> f16[d]
    "rope_sin",      // (i64 pos, i64 const d) -> f16[d]
    "zeros",         // (i64 const n) -> f16[n]
    "zeros_i64",     // (i64 const n) -> i64[n] — host constructor for i64 tensor args
    "self_token",    // () -> token — witnessed identity (id, epoch)
    "witness",       // (str tag, any val) -> unit — hash-chained log entry
    "die",           // () -> unit — halt the organism with attestation
    "migrate",       // (str path) -> unit — serialize full VM state
    "rand",          // () -> f64 — deterministic PRNG, stoch-typed
    "has",           // (map<K,V>, K) -> bool
    "keys",          // (map<K,V>) -> [K]
    "contains",      // (str, str) -> bool
    "split",         // (str, str) -> [str]
    "slice_str",     // (str, i64, i64) -> str
    "dfa_compile",   // ([str]) -> dfa — Aho-Corasick compiler (macuahuitl)
    "dfa_scan",      // (dfa, str) -> i64 — streaming DFA match index (-1 if clean)
    "quorum",        // (str topic, [Vote]) -> QuorumVerdict — dissenting council (tokala)
    "propose_patch", // (str target, str old, str new, str reason) -> Decision (akicita/xipe, cap `patch`)
    "erase", // (str subject, str payload) -> str — certified erasure (camazotz, cap `erase`)
    "read_file", // (str path) -> str (cap `fs`)
    "write_file", // (str path, str content) -> unit (cap `fs`)
    "write_bytes", // (str path, [i64] bytes 0..255) -> unit — raw binary emission (cap `fs`)
    "write_safetensors_i64", // (str path, str tensor, [i64] shape, [i64] data) -> unit — I64 safetensors (cap `fs`)
    "read_safetensors_i64", // (str path, str tensor) -> [i64] — exact host-side decode (cap `fs`)
    "zeros_i64n", // ([i64] literal shape) -> i64[dims] tensor — ND zero tensor for i64 program args
    "cortex_ask", // (str prompt) -> str — SLICKS bridge (cap `cortex`, stoch)
    "sha256", // (str) -> str — hex sha-256, det (firing chain, dedupe fingerprints)
    "parse_num", // (str) -> f64 — NaN on non-numeric, det (threshold triggers)
    "ckpt",  // (str path) -> unit — streaming safetensors param checkpoint
    "inspect", // (str path) -> str — universal format evidence JSON (cap `dissect`)
    "dissect", // (str path) -> str — haruspex Mach-O/dyld audit JSON (cap `dissect`)
    "mach_strings", // (str path, i64 min) -> [str] — offset+text strings (cap `dissect`)
    "hunt",  // (str path, str needle) -> [str] — string→xref→disasm context (cap `dissect`)
    "dyld_list", // (str grep) -> [str] — shared-cache image paths (cap `dissect`)
    "dyld_carve", // (str name, str out) -> str — carve cached image to disk (cap `dissect`+`fs`)
    "bin_diff", // (str old, str new) -> str — evidence diff JSON (cap `dissect`)
    "disasm_at", // (str path, str addr) -> [str] — linear disasm at vaddr (cap `dissect`)
    "bitand", // (i64, i64) -> i64 — pure bitwise and (rev-safe)
    "bitor",  // (i64, i64) -> i64 — pure bitwise or (rev-safe)
    "bitxor", // (i64, i64) -> i64 — pure bitwise xor (rev-safe)
    "shl",    // (i64, i64) -> i64 — shift left, amount masked to 0..63
    "shr",    // (i64, i64) -> i64 — shift right (logical), masked
    "rotl",   // (i64, i64) -> i64 — rotate left, masked
    "ror",    // (i64, i64) -> i64 — rotate right, masked
    "ancilla", // () -> Qubit — allocate a linear quantum wire
    "uncompute", // (Qubit) -> unit — coherently uncompute a linear ancilla
    "measure", // (Qubit) -> i64 — measure and consume a linear qubit
    "x",      // (Qubit) -> Qubit — Pauli X, linear move-through
    "h",      // (Qubit) -> Qubit — Hadamard, linear move-through
    "z",      // (Qubit) -> Qubit — Pauli Z, linear move-through
    "s",      // (Qubit) -> Qubit — phase S, linear move-through
    "sdg",    // (Qubit) -> Qubit — phase S-dagger, linear move-through
    "t",      // (Qubit) -> Qubit — phase T, linear move-through
    "tdg",    // (Qubit) -> Qubit — phase T-dagger, linear move-through
    "cx",     // (Qubit, Qubit) -> QReg<2> — explicit CNOT fan-out/consume
    "qreg_x", // (QReg<N>) -> QReg<N>
    "qreg_h", // (QReg<N>) -> QReg<N>
    "qreg_z", // (QReg<N>) -> QReg<N>
    "qreg_s", // (QReg<N>) -> QReg<N>
    "qreg_sdg", // (QReg<N>) -> QReg<N>
    "qreg_t", // (QReg<N>) -> QReg<N>
    "qreg_tdg", // (QReg<N>) -> QReg<N>
    "qreg_cx", // (QReg<N>, i64 ctrl, i64 tgt) -> QReg<N>
    "qreg_measure", // (QReg<N>, i64 idx) -> i64 — measure consumes the register
    "__closure_new", // (i64 fn_idx, captures...) -> closure value (internal)
];

/// natives that are pure functions of their arguments — no effects,
/// no capabilities, deterministic. `rev host fn` bodies may call
/// these (they are the ARX primitive set); every other call stays
/// banned inside reversible host code.
pub const PURE_NATIVE_NAMES: &[&str] = &[
    "bitand", "bitor", "bitxor", "shl", "shr", "rotl", "ror",
];

/// Capabilities required by a native — a native may need more than one
/// (e.g. `dyld_carve` reads the dyld cache AND writes to disk).
pub fn native_caps(name: &str) -> &'static [&'static str] {
    match name {
        "propose_patch" => &["patch"],
        "erase" => &["erase"],
        "read_file" | "write_file" | "write_bytes" | "write_safetensors_i64"
        | "read_safetensors_i64" | "ckpt" => &["fs"],
        "cortex_ask" => &["cortex"],
        "inspect" | "dissect" | "mach_strings" | "hunt" | "dyld_list" | "bin_diff"
        | "disasm_at" => &["dissect"],
        "dyld_carve" => &["dissect", "fs"],
        _ => &[],
    }
}

/// Whether a native is intrinsically stochastic (`stoch`).
pub fn native_is_stoch(name: &str) -> bool {
    matches!(name, "rand" | "cortex_ask")
}

/// Canonicalize `cap::net` and `net` to the same capability token.
pub fn norm_cap(s: &str) -> String {
    s.strip_prefix("cap::").unwrap_or(s).to_string()
}

#[derive(Debug, Clone)]
pub enum HE {
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    /// local variable — name resolved to a slot at bytecode compile.
    Var(String),
    /// a global: param tensor, state-field mirror, or program value.
    Global(u32),
    Un(UnOp, Box<HT>),
    Bin(BinOp, Box<HT>, Box<HT>),
    Transpose(Box<HT>),
    Call(u32, Vec<HT>),
    /// call to an `extern` FFI function bound from Rust or Swift.
    CallExt(u32, Vec<HT>),
    /// direct call of a known program — `layer(x, pos)`.
    CallAne(u32, Vec<HT>),
    /// call through a program-typed value — `p(x)` where p: ane(...).
    CallDyn(Box<HT>, Vec<HT>),
    Native(u32, Vec<HT>),
    Index(Box<HT>, Box<HT>),
    Field(Box<HT>, u32),
    VecLit(Vec<HT>),
    MapLit(Vec<(HT, HT)>),
    /// struct idx + field values in declaration order.
    StructLit(u32, Vec<HT>),
    /// enum idx + variant idx + payload values.
    EnumLit(u32, u32, Vec<HT>),
}

#[derive(Debug, Clone)]
pub struct HT {
    pub e: HE,
    pub ty: RTy,
}

#[derive(Debug, Clone)]
pub enum StoreT {
    /// `v[i] = e` — vec element, map entry, or tensor element write.
    Index(HT, HT),
    /// `s.f = e` — struct field write.
    Field(HT, u32),
}

#[derive(Debug, Clone)]
pub enum HS {
    Let {
        name: String,
        mutable: bool,
        expr: HT,
    },
    Assign {
        name: String,
        op: AssignOp,
        expr: HT,
    },
    Store {
        target: StoreT,
        expr: HT,
    },
    If {
        cond: HT,
        then: Vec<HS>,
        els: Vec<HS>,
    },
    Match {
        expr: HT,
        /// `(Some(variant_idx) | None for wildcard, bound vars, body)`
        arms: Vec<(Option<u32>, Vec<(String, RTy)>, Vec<HS>)>,
    },
    While {
        cond: HT,
        body: Vec<HS>,
    },
    For {
        var: String,
        lo: HT,
        hi: HT,
        body: Vec<HS>,
    },
    Break,
    Continue,
    Return(Option<HT>),
    Expr(HT),
}

#[derive(Debug, Clone)]
pub struct HFnT {
    pub name: String,
    pub args: Vec<(String, RTy)>,
    pub ret: RTy,
    pub is_reflex: bool,
    pub det: bool,
    pub caps: Vec<String>,
    pub body: Vec<HS>,
}

/// a global slot's source: param tensor (resolved weights), a live
/// state-field mirror, a host data table, or an ane program value.
#[derive(Debug, Clone)]
pub enum GVal {
    Param {
        name: String,
        ty: CTy,
        src: Option<String>,
    },
    Table {
        name: String,
        ty: CTy,
        src: Option<String>,
    },
    State {
        key: String,
        port: String,
        ty: CTy,
    },
    Prog {
        idx: u32,
    },
}

#[derive(Debug, Clone)]
pub struct HExtern {
    pub name: String,
    pub args: Vec<RTy>,
    pub ret: RTy,
    pub det: bool,
    pub caps: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct HProgram {
    pub fns: Vec<HFnT>,
    pub externs: Vec<HExtern>,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    /// globals in slot order — tensors and program values.
    pub globals: Vec<(String, GVal, RTy)>,
    /// `main`'s index into fns, if present.
    pub entry: Option<usize>,
    /// declared `treaty` terms: name → (allow verbs, deny verbs).
    /// Peer externs negotiate against this table at connect time.
    pub treaties: HashMap<String, (Vec<String>, Vec<String>)>,
}

#[derive(Clone, Default)]
struct GenEffects {
    caps: Vec<(String, usize, usize)>,
    stoch: Option<(String, usize, usize)>,
    steer: Option<(String, usize, usize)>,
    callees: Vec<(usize, usize, usize)>,
}

struct Hk {
    fns: HashMap<String, u32>,
    fndecl: Vec<HFn>,
    fnlocs: Vec<(usize, usize)>,
    externs: Vec<HExtern>,
    ext_map: HashMap<String, u32>,
    structs: Vec<StructDef>,
    enums: Vec<EnumDef>,
    /// ane program name → (index, arg types, ret type)
    progs: HashMap<String, (u32, Vec<RTy>, RTy)>,
    /// param/state name → (global idx, RTy, sealed)
    globals: HashMap<String, (u32, RTy)>,
    /// sealed params — naming one here is the constitutional error.
    sealed: HashSet<String>,
    glist: Vec<(String, GVal, RTy)>,
    /// state block name → field name → global idx
    states: HashMap<String, HashMap<String, u32>>,
    /// `rev fn` name → its inverse program name (`inv` clause target
    /// or the derived `{name}_inv`) — `uncall` resolves through this.
    rev_invs: HashMap<String, String>,
    /// call-graph tracking per current fn index
    cur_fn: usize,
    callees: Vec<HashSet<(usize, usize, usize)>>,
    direct_caps: Vec<Vec<(String, usize, usize)>>,
    direct_stoch: Vec<Option<(String, usize, usize)>>,
    direct_steering: Vec<Option<(String, usize, usize)>>,
    /// unique counter for `?` try/propagate hoisted temporaries.
    try_seq: usize,
    /// active generic type substitution while checking a generic instance.
    gmap: HashMap<String, RTy>,
    /// closure templates hoisted by the parser (`__closure_N`).
    closure_templates: HashMap<String, Sp<HFn>>,
    /// generic host fn templates: name -> (template, type parameter names).
    generic_decls: HashMap<String, (Sp<HFn>, Vec<String>)>,
    /// number of ordinary host fns; synthetic instances append after them.
    base_nfns: usize,
    /// synthetic closure/generic function bodies emitted at the end of HProgram.fns.
    extra_fns: Vec<HFnT>,
    /// recursion guard for generic instantiation.
    generic_depth: usize,
    /// monomorphic instances keyed by (generic name, concrete arg types).
    generic_cache: HashMap<(String, Vec<String>), u32>,
    /// effects recorded while checking each generic instance.
    generic_effects: HashMap<u32, GenEffects>,
}

#[derive(Clone, Debug)]
struct HBind {
    ty: RTy,
    mutable: bool,
    moved: bool,
}

type HEnv = Vec<HashMap<String, HBind>>; // name → binding

fn is_linear(t: &RTy) -> bool {
    matches!(t, RTy::Qubit | RTy::QReg(_))
}

fn lookup<'a>(env: &'a HEnv, n: &str) -> Option<&'a HBind> {
    env.iter().rev().find_map(|s| s.get(n))
}

fn lookup_mut<'a>(env: &'a mut HEnv, n: &str) -> Option<&'a mut HBind> {
    env.iter_mut().rev().find_map(|s| s.get_mut(n))
}

fn closure_lit_ty(e: &Expr) -> Option<RTy> {
    match e {
        Expr::Int(_) => Some(RTy::I64),
        Expr::Lit(_) => Some(RTy::F64),
        Expr::Str(_) => Some(RTy::Str),
        Expr::Bool(_) => Some(RTy::Bool),
        Expr::Unary(UnOp::Neg, inner) => match &inner.v {
            Expr::Int(_) => Some(RTy::I64),
            Expr::Lit(_) => Some(RTy::F64),
            _ => None,
        },
        _ => None,
    }
}
fn closure_hints_expr(e: &Sp<Expr>, params: &HashSet<String>, hints: &mut HashMap<String, RTy>) {
    match &e.v {
        Expr::Bin(op, a, b) => {
            let check = |side: &Sp<Expr>, other: &Sp<Expr>, hints: &mut HashMap<String, RTy>| {
                if let Expr::Ident(n) = &side.v {
                    if params.contains(n) && !hints.contains_key(n) {
                        if let Some(t) = closure_lit_ty(&other.v) {
                            let ok = match (&t, op) {
                                (RTy::Str, BinOp::Add | BinOp::Eq | BinOp::Ne) => true,
                                (RTy::F64, _) => true,
                                (RTy::I64, _) => true,
                                (RTy::Bool, BinOp::Eq | BinOp::Ne | BinOp::And | BinOp::Or) => true,
                                _ => false,
                            };
                            if ok {
                                hints.insert(n.clone(), t);
                            }
                        }
                    }
                }
            };
            check(a, b, hints);
            check(b, a, hints);
            closure_hints_expr(a, params, hints);
            closure_hints_expr(b, params, hints);
        }
        Expr::Unary(_, a) | Expr::Transpose(a) | Expr::Try(a) | Expr::Field(a, _) => {
            closure_hints_expr(a, params, hints)
        }
        Expr::Call(_, args, named) => {
            for a in args { closure_hints_expr(a, params, hints); }
            for (_, a) in named { closure_hints_expr(a, params, hints); }
        }
        Expr::Uncall(_, args) => for a in args { closure_hints_expr(a, params, hints); },
        Expr::VecLit(xs) => for x in xs { closure_hints_expr(x, params, hints); },
        Expr::MapLit(xs) => for (k, v) in xs {
            closure_hints_expr(k, params, hints);
            closure_hints_expr(v, params, hints);
        },
        Expr::StructLit(_, fs) => for (_, v) in fs { closure_hints_expr(v, params, hints); },
        Expr::Index(base, idxs) => {
            closure_hints_expr(base, params, hints);
            for ix in idxs {
                if let Index::Expr(x) = &ix.v { closure_hints_expr(x, params, hints); }
            }
        }
        _ => {}
    }
}
fn closure_hints_stmts(stmts: &[Sp<Stmt>], params: &HashSet<String>, hints: &mut HashMap<String, RTy>) {
    for s in stmts {
        match &s.v {
            Stmt::Let { expr, .. } | Stmt::Assign { expr, .. } => closure_hints_expr(expr, params, hints),
            Stmt::Store { target, expr, .. } => {
                closure_hints_expr(target, params, hints);
                closure_hints_expr(expr, params, hints);
            }
            Stmt::If { cond, then, els } => {
                closure_hints_expr(cond, params, hints);
                closure_hints_stmts(then, params, hints);
                closure_hints_stmts(els, params, hints);
            }
            Stmt::While { cond, body } => {
                closure_hints_expr(cond, params, hints);
                closure_hints_stmts(body, params, hints);
            }
            Stmt::For { lo, hi, body, .. } => {
                closure_hints_expr(lo, params, hints);
                closure_hints_expr(hi, params, hints);
                closure_hints_stmts(body, params, hints);
            }
            Stmt::Match { expr, arms } => {
                closure_hints_expr(expr, params, hints);
                for (_, body) in arms { closure_hints_stmts(body, params, hints); }
            }
            Stmt::Return(Some(e)) | Stmt::Expr(e) => closure_hints_expr(e, params, hints),
            _ => {}
        }
    }
}

fn flatten_pat(p: &Pat, out: &mut Vec<Pat>) {
    match p {
        Pat::Or(ps) => for q in ps { flatten_pat(q, out); },
        other => out.push(other.clone()),
    }
}

fn bind(env: &mut HEnv, name: &str, ty: RTy, mutable: bool) {
    env.last_mut().unwrap().insert(
        name.to_string(),
        HBind {
            ty,
            mutable,
            moved: false,
        },
    );
}

fn pop_scope_checked(env: &mut HEnv, l: usize, c: usize) -> CResult<()> {
    if let Some(scope) = env.pop() {
        for (n, b) in scope {
            if is_linear(&b.ty) && !b.moved {
                return diag(
                    format!("linear value `{n}` must be consumed or returned before leaving scope"),
                    l,
                    c,
                );
            }
        }
    }
    Ok(())
}

fn check_linear_consumed(env: &HEnv, l: usize, c: usize) -> CResult<()> {
    for scope in env {
        for (n, b) in scope {
            if is_linear(&b.ty) && !b.moved {
                return diag(
                    format!("linear value `{n}` must be consumed or returned exactly once"),
                    l,
                    c,
                );
            }
        }
    }
    Ok(())
}

fn check_outer_linear_unchanged(before: &HEnv, after: &HEnv, l: usize, c: usize) -> CResult<()> {
    for (si, scope) in before.iter().enumerate() {
        for (n, b) in scope {
            if !is_linear(&b.ty) {
                continue;
            }
            let now = after
                .get(si)
                .and_then(|s| s.get(n))
                .map(|x| x.moved)
                .unwrap_or(b.moved);
            if now != b.moved {
                return diag(
                    format!("linear value `{n}` cannot be moved inside a loop or match arm"),
                    l,
                    c,
                );
            }
        }
    }
    Ok(())
}

fn merge_if_linear(before: &HEnv, then_env: &HEnv, else_env: &HEnv, env: &mut HEnv, l: usize, c: usize) -> CResult<()> {
    for (si, scope) in before.iter().enumerate() {
        for (n, b) in scope {
            if !is_linear(&b.ty) {
                continue;
            }
            let tm = then_env.get(si).and_then(|s| s.get(n)).map(|x| x.moved).unwrap_or(b.moved);
            let em = else_env.get(si).and_then(|s| s.get(n)).map(|x| x.moved).unwrap_or(b.moved);
            if tm != em {
                return diag(
                    format!("linear value `{n}` must be consumed in both branches of `if`"),
                    l,
                    c,
                );
            }
            if let Some(dst) = env.get_mut(si).and_then(|s| s.get_mut(n)) {
                dst.moved = tm;
            }
        }
    }
    Ok(())
}

/// Replace the innermost/leftmost `Expr::Try` in `e` with a temporary
/// identifier and return the removed `Try` expression for hoisting into a
/// synthetic `let tmp = inner?;` statement. Returns `None` when no `Try`
/// remains in this expression.
fn hoist_try_in_expr(e: &mut Sp<Expr>, tmp: &str) -> Option<Sp<Expr>> {
    if let Expr::Try(inner) = &mut e.v {
        // Hoist any nested try first so the synthetic let has a clean RHS.
        if let Some(t) = hoist_try_in_expr(inner, tmp) {
            return Some(t);
        }
        let l = e.line;
        let c = e.col;
        let old = std::mem::replace(&mut e.v, Expr::Ident(tmp.to_string()));
        let inner = match old {
            Expr::Try(inner) => inner,
            _ => unreachable!(),
        };
        return Some(sp(Expr::Try(inner), l, c));
    }
    match &mut e.v {
        Expr::VecLit(items) => {
            for it in items.iter_mut() {
                if let Some(t) = hoist_try_in_expr(it, tmp) {
                    return Some(t);
                }
            }
            None
        }
        Expr::MapLit(items) => {
            for (k, v) in items.iter_mut() {
                if let Some(t) = hoist_try_in_expr(k, tmp) {
                    return Some(t);
                }
                if let Some(t) = hoist_try_in_expr(v, tmp) {
                    return Some(t);
                }
            }
            None
        }
        Expr::StructLit(_, fields) => {
            for (_, v) in fields.iter_mut() {
                if let Some(t) = hoist_try_in_expr(v, tmp) {
                    return Some(t);
                }
            }
            None
        }
        Expr::Unary(_, x) | Expr::Transpose(x) | Expr::Field(x, _) => hoist_try_in_expr(x, tmp),
        Expr::Bin(_, a, b) => {
            hoist_try_in_expr(a, tmp).or_else(|| hoist_try_in_expr(b, tmp))
        }
        Expr::Call(_, pos, named) => {
            for a in pos.iter_mut() {
                if let Some(t) = hoist_try_in_expr(a, tmp) {
                    return Some(t);
                }
            }
            for (_, a) in named.iter_mut() {
                if let Some(t) = hoist_try_in_expr(a, tmp) {
                    return Some(t);
                }
            }
            None
        }
        Expr::Uncall(_, args) => {
            for a in args.iter_mut() {
                if let Some(t) = hoist_try_in_expr(a, tmp) {
                    return Some(t);
                }
            }
            None
        }
        Expr::Index(base, idxs) => {
            if let Some(t) = hoist_try_in_expr(base, tmp) {
                return Some(t);
            }
            for ix in idxs.iter_mut() {
                match &mut ix.v {
                    Index::Expr(x) => {
                        if let Some(t) = hoist_try_in_expr(x, tmp) {
                            return Some(t);
                        }
                    }
                    Index::Range(a, b) => {
                        if let Some(x) = a.as_mut() {
                            if let Some(t) = hoist_try_in_expr(x, tmp) {
                                return Some(t);
                            }
                        }
                        if let Some(x) = b.as_mut() {
                            if let Some(t) = hoist_try_in_expr(x, tmp) {
                                return Some(t);
                            }
                        }
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Hoist a `?` out of expressions evaluated at the current statement scope.
/// Nested statement blocks are left for their own `stmts()` pass, so their
/// bindings remain in the right arm scope.
fn hoist_try_in_stmt(s: &mut Sp<Stmt>, tmp: &str) -> Option<Sp<Expr>> {
    match &mut s.v {
        Stmt::Let { expr, .. }
        | Stmt::Assign { expr, .. }
        | Stmt::Expr(expr)
        | Stmt::Return(Some(expr)) => hoist_try_in_expr(expr, tmp),
        Stmt::Return(None) | Stmt::Break | Stmt::Continue => None,
        Stmt::Store { target, expr, .. } => {
            hoist_try_in_expr(target, tmp).or_else(|| hoist_try_in_expr(expr, tmp))
        }
        Stmt::If { cond, .. }
        | Stmt::While { cond, .. }
        | Stmt::Match { expr: cond, .. } => hoist_try_in_expr(cond, tmp),
        Stmt::RevIf { test, assertion, .. } => {
            hoist_try_in_expr(test, tmp).or_else(|| hoist_try_in_expr(assertion, tmp))
        }
        Stmt::For { lo, hi, .. } => {
            hoist_try_in_expr(lo, tmp).or_else(|| hoist_try_in_expr(hi, tmp))
        }
        Stmt::Uncall { args, .. } => {
            for a in args.iter_mut() {
                if let Some(t) = hoist_try_in_expr(a, tmp) {
                    return Some(t);
                }
            }
            None
        }
        Stmt::Swap { left, right } => {
            hoist_try_in_expr(left, tmp).or_else(|| hoist_try_in_expr(right, tmp))
        }
    }
}

impl Hk {
    fn show(&self, t: &RTy) -> String {
        t.show(&self.structs, &self.enums)
    }

    fn resolve(&self, t: &HTy, l: usize, c: usize) -> CResult<RTy> {
        Ok(match t {
            HTy::I64 => RTy::I64,
            HTy::U32 => RTy::U32,
            HTy::U64 => RTy::U64,
            HTy::I128 => RTy::I128,
            HTy::U128 => RTy::U128,
            HTy::F64 => RTy::F64,
            HTy::Bool => RTy::Bool,
            HTy::Str => RTy::Str,
            HTy::Unit => RTy::Unit,
            HTy::Token => RTy::Token,
            HTy::Dfa => RTy::Dfa,
            HTy::Peer => RTy::Peer,
            HTy::Qubit => RTy::Qubit,
            HTy::QReg(n) => RTy::QReg(*n),
            HTy::Tensor(ty) => {
                let mut dims = Vec::new();
                for d in &ty.dims {
                    match d {
                        Dim::Lit(n) => dims.push(*n),
                        Dim::Name(s) => {
                            return diag(
                                format!("host tensors need literal dims — {s} is generic"),
                                l,
                                c,
                            )
                        }
                    }
                }
                RTy::Tensor(CTy { dt: ty.dt, dims })
            }
            HTy::Vec(inner) => RTy::Vec(Box::new(self.resolve(inner, l, c)?)),
            HTy::Map(kt, vt) => {
                let rk = self.resolve(kt, l, c)?;
                if !matches!(rk, RTy::Str | RTy::I64) {
                    return diag(
                        format!("map keys must be str or i64, found {}", self.show(&rk)),
                        l,
                        c,
                    );
                }
                let rv = self.resolve(vt, l, c)?;
                RTy::Map(Box::new(rk), Box::new(rv))
            }
            // `det T` resolves to T — the qualifier is a flow contract
            // enforced by the provenance pass, not a distinct type.
            HTy::Det(inner) => self.resolve(inner, l, c)?,
            HTy::Struct(name) => {
                if let Some(t) = self.gmap.get(name) {
                    return Ok(t.clone());
                }
                if let Some(i) = self.structs.iter().position(|(n, _)| n == name) {
                    RTy::Struct(i as u32)
                } else if let Some(i) = self.enums.iter().position(|(n, _)| n == name) {
                    RTy::Enum(i as u32)
                } else {
                    return diag(format!("no struct or enum {name:?}"), l, c);
                }
            }
            HTy::AneFn(args, ret) => RTy::AneFn(
                args.iter()
                    .map(|a| self.resolve(a, l, c))
                    .collect::<CResult<Vec<_>>>()?,
                Box::new(self.resolve(ret, l, c)?),
            ),
        })
    }

    fn find_enum_variant(&self, s: &str) -> Option<(u32, u32, Vec<RTy>)> {
        let (ename, vname) = s.split_once("::")?;
        let ei = self.enums.iter().position(|(n, _)| n == ename)?;
        let vi = self.enums[ei].1.iter().position(|(vn, _)| vn == vname)?;
        let ptys = self.enums[ei].1[vi].1.clone();
        Some((ei as u32, vi as u32, ptys))
    }

    fn expr_expected(
        &mut self,
        e: &Sp<Expr>,
        env: &mut HEnv,
        loops: usize,
        expected: Option<&RTy>,
    ) -> CResult<HT> {
        if let Expr::Call(n, pos, named) = &e.v {
            if n.starts_with("__closure_") {
                if named.is_empty() {
                    return self.closure_expr(n, pos, env, loops, e.line, e.col, expected);
                }
                if named.iter().all(|(k, _)| k.v.starts_with("__arg")) {
                    let cl = self.closure_expr(n, pos, env, loops, e.line, e.col, expected)?;
                    let call_args: Vec<Sp<Expr>> = named.iter().map(|(_, a)| a.clone()).collect();
                    return self.call_closure_value(cl, &call_args, env, loops, e.line, e.col);
                }
                return diag("closures use positional arguments", e.line, e.col);
            }
        }
        self.expr(e, env, loops)
    }

    fn expr(&mut self, e: &Sp<Expr>, env: &mut HEnv, loops: usize) -> CResult<HT> {
        let _ = loops;
        let (l, c) = (e.line, e.col);
        match &e.v {
            Expr::Try(_) => diag("`?` could not be desugared in this expression position", l, c),
            Expr::Int(n) => Ok(HT {
                e: HE::I64(*n),
                ty: RTy::I64,
            }),
            Expr::Lit(f) => Ok(HT {
                e: HE::F64(*f),
                ty: RTy::F64,
            }),
            Expr::Bool(b) => Ok(HT {
                e: HE::Bool(*b),
                ty: RTy::Bool,
            }),
            Expr::Str(s) => Ok(HT {
                e: HE::Str(s.clone()),
                ty: RTy::Str,
            }),
            Expr::VecLit(items) => {
                if items.is_empty() {
                    return diag(
                        "empty vec literal needs a type annotation — `let v: [i64] = []`",
                        l,
                        c,
                    );
                }
                let mut titems = Vec::new();
                let mut ety: Option<RTy> = None;
                for it in items {
                    let t = self.expr(it, env, loops)?;
                    match &ety {
                        None => ety = Some(t.ty.clone()),
                        Some(w) if *w == t.ty => {}
                        Some(w) => {
                            return diag(
                                format!(
                                    "vec literal mixes {} and {}",
                                    self.show(w),
                                    self.show(&t.ty)
                                ),
                                it.line,
                                it.col,
                            )
                        }
                    }
                    titems.push(t);
                }
                let ty = RTy::Vec(Box::new(ety.unwrap()));
                Ok(HT {
                    e: HE::VecLit(titems),
                    ty,
                })
            }
            Expr::MapLit(items) => {
                if items.is_empty() {
                    return diag(
                        "empty map literal needs a type annotation — `let m: {str: i64} = {}`",
                        l,
                        c,
                    );
                }
                let mut titems = Vec::new();
                let mut kty: Option<RTy> = None;
                let mut vty: Option<RTy> = None;
                for (ke, ve) in items {
                    let tk = self.expr(ke, env, loops)?;
                    if !matches!(tk.ty, RTy::Str | RTy::I64) {
                        return diag(
                            format!("map keys must be str or i64, found {}", self.show(&tk.ty)),
                            ke.line,
                            ke.col,
                        );
                    }
                    let tv = self.expr(ve, env, loops)?;
                    match &kty {
                        None => kty = Some(tk.ty.clone()),
                        Some(w) if *w == tk.ty => {}
                        Some(w) => {
                            return diag(
                                format!(
                                    "map literal mixes key types {} and {}",
                                    self.show(w),
                                    self.show(&tk.ty)
                                ),
                                ke.line,
                                ke.col,
                            )
                        }
                    }
                    match &vty {
                        None => vty = Some(tv.ty.clone()),
                        Some(w) if *w == tv.ty => {}
                        Some(w) => {
                            return diag(
                                format!(
                                    "map literal mixes value types {} and {}",
                                    self.show(w),
                                    self.show(&tv.ty)
                                ),
                                ve.line,
                                ve.col,
                            )
                        }
                    }
                    titems.push((tk, tv));
                }
                let ty = RTy::Map(Box::new(kty.unwrap()), Box::new(vty.unwrap()));
                Ok(HT {
                    e: HE::MapLit(titems),
                    ty,
                })
            }
            Expr::StructLit(name, fields) => {
                let si = self
                    .structs
                    .iter()
                    .position(|(n, _)| n == &name.v)
                    .ok_or(())
                    .map_err(|_| Diag {
                        msg: format!("no struct {:?}", name.v),
                        line: name.line,
                        col: name.col,
                    })? as u32;
                let decl = self.structs[si as usize].1.clone();
                let mut ordered: Vec<Option<HT>> = vec![None; decl.len()];
                for (fname, fe) in fields {
                    let fi = decl
                        .iter()
                        .position(|(n, _)| n == &fname.v)
                        .ok_or(())
                        .map_err(|_| Diag {
                            msg: format!("{} has no field {}", name.v, fname.v),
                            line: fname.line,
                            col: fname.col,
                        })?;
                    let t = self.expr(fe, env, loops)?;
                    if t.ty != decl[fi].1 {
                        return diag(
                            format!(
                                "field {} wants {}, found {}",
                                fname.v,
                                self.show(&decl[fi].1),
                                self.show(&t.ty)
                            ),
                            fe.line,
                            fe.col,
                        );
                    }
                    ordered[fi] = Some(t);
                }
                let mut vals = Vec::new();
                for (i, o) in ordered.into_iter().enumerate() {
                    match o {
                        Some(t) => vals.push(t),
                        None => {
                            return diag(
                                format!("struct {} missing field {}", name.v, decl[i].0),
                                l,
                                c,
                            )
                        }
                    }
                }
                Ok(HT {
                    e: HE::StructLit(si, vals),
                    ty: RTy::Struct(si),
                })
            }
            Expr::Ident(s) => {
                if let Some((ei, vi, ptys)) = self.find_enum_variant(s) {
                    if !ptys.is_empty() {
                        return diag(
                            format!("variant {s} expects {} payload arg(s)", ptys.len()),
                            l,
                            c,
                        );
                    }
                    return Ok(HT {
                        e: HE::EnumLit(ei, vi, Vec::new()),
                        ty: RTy::Enum(ei),
                    });
                }
                if let Some(b) = lookup_mut(env, s) {
                    if is_linear(&b.ty) {
                        if b.moved {
                            return diag(
                                format!("use after move: linear value `{s}` was already consumed"),
                                l,
                                c,
                            );
                        }
                        b.moved = true;
                    }
                    let ty = b.ty.clone();
                    return Ok(HT {
                        e: HE::Var(s.clone()),
                        ty,
                    });
                }
                if let Some(&(gi, ref ty)) = self.globals.get(s) {
                    return Ok(HT {
                        e: HE::Global(gi),
                        ty: ty.clone(),
                    });
                }
                if self.sealed.contains(s) {
                    return diag(
                        format!(
                            "sealed param {s:?} cannot be named in host code — the boundary holds"
                        ),
                        l,
                        c,
                    );
                }
                diag(format!("unknown name {s:?}"), l, c)
            }
            Expr::Unary(op, a) => {
                let a = self.expr(a, env, loops)?;
                match op {
                    UnOp::Neg => match a.ty {
                        RTy::I64 | RTy::F64 | RTy::U32 | RTy::U64 | RTy::I128 | RTy::U128 => Ok(HT {
                            ty: a.ty.clone(),
                            e: HE::Un(*op, Box::new(a)),
                        }),
                        _ => diag(
                            format!("- requires i64/f64, found {}", self.show(&a.ty)),
                            l,
                            c,
                        ),
                    },
                    UnOp::Not => match a.ty {
                        RTy::Bool => Ok(HT {
                            e: HE::Un(*op, Box::new(a)),
                            ty: RTy::Bool,
                        }),
                        _ => diag(format!("! requires bool, found {}", self.show(&a.ty)), l, c),
                    },
                }
            }
            Expr::Bin(op, a, b) => {
                let a = self.expr(a, env, loops)?;
                let b = self.expr(b, env, loops)?;
                let same = a.ty == b.ty;
                let ty = match op {
                    BinOp::Add => match (&a.ty, &b.ty) {
                        (RTy::I64, RTy::I64) => RTy::I64,
                        (RTy::U32, RTy::U32) => RTy::U32,
                        (RTy::U64, RTy::U64) => RTy::U64,
                        (RTy::I128, RTy::I128) => RTy::I128,
                        (RTy::U128, RTy::U128) => RTy::U128,
                        (RTy::F64, RTy::F64) => RTy::F64,
                        (RTy::Str, RTy::Str) => RTy::Str,
                        (RTy::Tensor(ta), RTy::Tensor(tb))
                            if ta.dims == tb.dims && ta.dt == tb.dt =>
                        {
                            RTy::Tensor(ta.clone())
                        }
                        (RTy::Tensor(ta), RTy::I64 | RTy::F64) => RTy::Tensor(ta.clone()),
                        (RTy::I64 | RTy::F64, RTy::Tensor(tb)) => RTy::Tensor(tb.clone()),
                        _ => {
                            return diag(
                                format!(
                                    "+ needs matching i64/f64/str, found {} and {}",
                                    self.show(&a.ty),
                                    self.show(&b.ty)
                                ),
                                l,
                                c,
                            )
                        }
                    },
                    BinOp::Sub | BinOp::Mul | BinOp::Div => match (&a.ty, &b.ty) {
                        (RTy::I64, RTy::I64) => RTy::I64,
                        (RTy::U32, RTy::U32) => RTy::U32,
                        (RTy::U64, RTy::U64) => RTy::U64,
                        (RTy::I128, RTy::I128) => RTy::I128,
                        (RTy::U128, RTy::U128) => RTy::U128,
                        (RTy::F64, RTy::F64) => RTy::F64,
                        (RTy::Tensor(ta), RTy::Tensor(tb))
                            if ta.dims == tb.dims && ta.dt == tb.dt =>
                        {
                            RTy::Tensor(ta.clone())
                        }
                        (RTy::Tensor(ta), RTy::I64 | RTy::F64) => RTy::Tensor(ta.clone()),
                        (RTy::I64 | RTy::F64, RTy::Tensor(tb)) => RTy::Tensor(tb.clone()),
                        _ => {
                            return diag(
                                format!(
                                    "arithmetic needs matching i64/f64, found {} and {}",
                                    self.show(&a.ty),
                                    self.show(&b.ty)
                                ),
                                l,
                                c,
                            )
                        }
                    },
                    BinOp::Mod => match (&a.ty, &b.ty) {
                        (RTy::I64, RTy::I64) => RTy::I64,
                        _ => return diag("% needs i64 operands", l, c),
                    },
                    BinOp::Eq | BinOp::Ne => {
                        if !same {
                            return diag(
                                format!(
                                    "== needs matching types, found {} and {}",
                                    self.show(&a.ty),
                                    self.show(&b.ty)
                                ),
                                l,
                                c,
                            );
                        }
                        RTy::Bool
                    }
                    BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge => match (&a.ty, &b.ty) {
                        (RTy::I64, RTy::I64)
                        | (RTy::U32, RTy::U32)
                        | (RTy::U64, RTy::U64)
                        | (RTy::I128, RTy::I128)
                        | (RTy::U128, RTy::U128)
                        | (RTy::F64, RTy::F64)
                        | (RTy::Str, RTy::Str) => RTy::Bool,
                        _ => {
                            return diag(
                                format!(
                                    "ordering needs i64/f64/str, found {} and {}",
                                    self.show(&a.ty),
                                    self.show(&b.ty)
                                ),
                                l,
                                c,
                            )
                        }
                    },
                    BinOp::And | BinOp::Or => match (&a.ty, &b.ty) {
                        (RTy::Bool, RTy::Bool) => RTy::Bool,
                        _ => return diag("&& and || need bool operands", l, c),
                    },
                    BinOp::MatMul => match (&a.ty, &b.ty) {
                        (RTy::Tensor(ta), RTy::Tensor(tb))
                            if ta.dims.len() >= 2
                                && tb.dims.len() >= 2
                                && ta.dt == tb.dt
                                && ta.dims[..ta.dims.len() - 2] == tb.dims[..tb.dims.len() - 2]
                                && ta.dims[ta.dims.len() - 1] == tb.dims[tb.dims.len() - 2] =>
                        {
                            let mut dims = ta.dims.clone();
                            *dims.last_mut().unwrap() = *tb.dims.last().unwrap();
                            RTy::Tensor(CTy {
                                dt: ta.dt,
                                dims,
                            })
                        }
                        _ => {
                            return diag(
                                format!(
                                    "@ needs matching-dtype tensors with contracting inner dims, found {} and {}",
                                    self.show(&a.ty),
                                    self.show(&b.ty)
                                ),
                                l,
                                c,
                            )
                        }
                    },
                };
                Ok(HT {
                    e: HE::Bin(*op, Box::new(a), Box::new(b)),
                    ty,
                })
            }
            Expr::Transpose(inner) => {
                let inner = self.expr(inner, env, loops)?;
                let in_ty = inner.ty.clone();
                match &in_ty {
                    RTy::Tensor(t) if t.dims.len() == 2 => Ok(HT {
                        e: HE::Transpose(Box::new(inner)),
                        ty: RTy::Tensor(CTy {
                            dt: t.dt,
                            dims: vec![t.dims[1], t.dims[0]],
                        }),
                    }),
                    _ => diag(
                        format!(
                            ".T needs a rank-2 tensor, found {}",
                            self.show(&inner.ty)
                        ),
                        l,
                        c,
                    ),
                }
            }
            Expr::Call(name, pos, named) => {
                if name.starts_with("__closure_") {
                    if named.is_empty() {
                        return self.closure_expr(name, pos, env, loops, l, c, None);
                    }
                    if named.iter().all(|(k, _)| k.v.starts_with("__arg")) {
                        let cl = self.closure_expr(name, pos, env, loops, l, c, None)?;
                        let call_args: Vec<Sp<Expr>> = named.iter().map(|(_, a)| a.clone()).collect();
                        return self.call_closure_value(cl, &call_args, env, loops, l, c);
                    }
                    return diag("closures use positional arguments", l, c);
                }
                if !named.is_empty() {
                    return diag("host calls are positional — no named args", l, c);
                }
                // `verify(e)` — the det attestation intrinsic: zero-cost
                // elision to `e`; the provenance pass treats the result
                // as det. The programmer asserts the value was checked.
                if name == "verify" {
                    if pos.len() != 1 {
                        return diag("verify takes exactly one arg", l, c);
                    }
                    return self.expr(&pos[0], env, loops);
                }
                self.call(name, pos, env, loops, l, c)
            }
            Expr::Uncall(name, args) => {
                // Janus `uncall` — dispatch the callee's inverse program:
                // the `inv` clause target, or the derived `{name}_inv`.
                let inv = match self.rev_invs.get(name) {
                    Some(i) => i.clone(),
                    None => {
                        return diag(
                            format!("`uncall {name}` — `{name}` is not a `rev fn`"),
                            l,
                            c,
                        )
                    }
                };
                self.call(&inv, args, env, loops, l, c)
            }
            Expr::Index(base, idxs) => {
                if idxs.len() != 1 {
                    return diag("host indexing takes one index — `v[i]`", l, c);
                }
                let idx = match &idxs[0].v {
                    Index::Expr(ie) => ie.clone(),
                    Index::Range(..) => {
                        return diag(
                            "host slices aren't supported — use a for loop",
                            idxs[0].line,
                            idxs[0].col,
                        )
                    }
                };
                let tb = self.expr(base, env, loops)?;
                let ti = self.expr(&idx, env, loops)?;
                let ty = match &tb.ty {
                    RTy::Map(kt, vt) => {
                        if ti.ty != **kt {
                            return diag(
                                format!(
                                    "map key must be {}, found {}",
                                    self.show(kt),
                                    self.show(&ti.ty)
                                ),
                                idx.line,
                                idx.col,
                            );
                        }
                        (**vt).clone()
                    }
                    RTy::Vec(t) => {
                        if ti.ty != RTy::I64 {
                            return diag(
                                format!("index must be i64, found {}", self.show(&ti.ty)),
                                idx.line,
                                idx.col,
                            );
                        }
                        (**t).clone()
                    }
                    RTy::Tensor(ct) => {
                        if ti.ty != RTy::I64 {
                            return diag(
                                format!("index must be i64, found {}", self.show(&ti.ty)),
                                idx.line,
                                idx.col,
                            );
                        }
                        if ct.dims.len() == 1 {
                            RTy::F64
                        } else if ct.dims.len() == 2 {
                            // row gather — `embed[tok]` reads a [N] row
                            // at runtime; this is the decode feedback.
                            RTy::Tensor(CTy {
                                dt: ct.dt,
                                dims: vec![ct.dims[1]],
                            })
                        } else {
                            return diag("host indexing supports rank 1-2 tensors", l, c);
                        }
                    }
                    RTy::Str => {
                        if ti.ty != RTy::I64 {
                            return diag(
                                format!("index must be i64, found {}", self.show(&ti.ty)),
                                idx.line,
                                idx.col,
                            );
                        }
                        RTy::Str
                    }
                    _ => return diag(format!("cannot index {}", self.show(&tb.ty)), l, c),
                };
                Ok(HT {
                    e: HE::Index(Box::new(tb), Box::new(ti)),
                    ty,
                })
            }
            Expr::Field(bx, f) => {
                // `prog.state.field` — a qualified state mirror.
                if let Expr::Field(ibx, is) = &bx.v {
                    if let Expr::Ident(p) = &ibx.v {
                        let qkey = format!("{p}.{}", is.v);
                        if let Some(fields) = self.states.get(&qkey).cloned() {
                            if let Some(&gi) = fields.get(&f.v) {
                                let ty = self
                                    .glist
                                    .get(gi as usize)
                                    .map(|(_, _, t)| t.clone())
                                    .unwrap_or(RTy::Unit);
                                return Ok(HT {
                                    e: HE::Global(gi),
                                    ty,
                                });
                            }
                            return diag(
                                format!("state {qkey} has no field {}", f.v),
                                f.line,
                                f.col,
                            );
                        }
                    }
                }
                // `state.field` — the on-chip mirror, readable as a tensor.
                if let Expr::Ident(s) = &bx.v {
                    if let Some(fields) = self.states.get(s).cloned() {
                        if let Some(&gi) = fields.get(&f.v) {
                            let ty = self
                                .globals
                                .get(&format!("{s}.{}", f.v))
                                .map(|(_, t)| t.clone())
                                .unwrap_or(RTy::Unit);
                            return Ok(HT {
                                e: HE::Global(gi),
                                ty,
                            });
                        }
                        return diag(format!("state {s} has no field {}", f.v), f.line, f.col);
                    }
                }
                let tb = self.expr(bx, env, loops)?;
                match &tb.ty {
                    RTy::Struct(si) => {
                        let decl = &self.structs[*si as usize].1;
                        let fi =
                            decl.iter()
                                .position(|(n, _)| n == &f.v)
                                .ok_or(())
                                .map_err(|_| Diag {
                                    msg: format!(
                                        "struct {} has no field {}",
                                        self.structs[*si as usize].0, f.v
                                    ),
                                    line: f.line,
                                    col: f.col,
                                })?;
                        Ok(HT {
                            ty: decl[fi].1.clone(),
                            e: HE::Field(Box::new(tb), fi as u32),
                        })
                    }
                    RTy::Token => match f.v.as_str() {
                        "id" => Ok(HT {
                            ty: RTy::I64,
                            e: HE::Field(Box::new(tb), 0),
                        }),
                        "epoch" => Ok(HT {
                            ty: RTy::I64,
                            e: HE::Field(Box::new(tb), 1),
                        }),
                        _ => diag("token fields are .id and .epoch", f.line, f.col),
                    },
                    _ => diag(
                        format!("{} has no fields", self.show(&tb.ty)),
                        f.line,
                        f.col,
                    ),
                }
            }
        }
    }

    fn closure_expr(
        &mut self,
        name: &str,
        pos: &[Sp<Expr>],
        env: &mut HEnv,
        loops: usize,
        l: usize,
        c: usize,
        expected: Option<&RTy>,
    ) -> CResult<HT> {
        let tpl = self
            .closure_templates
            .get(name)
            .cloned()
            .ok_or(()) .map_err(|_| Diag {
                msg: format!("unknown closure template `{name}`"),
                line: l,
                col: c,
            })?;
        let ncaptures = pos.len();
        if ncaptures > tpl.v.args.len() {
            return diag("closure capture count mismatch", l, c);
        }
        let mut targs: Vec<HT> = Vec::new();
        let mut capture_binds: Vec<(String, RTy)> = Vec::new();
        for (i, ae) in pos.iter().enumerate() {
            let t = self.expr(ae, env, loops)?;
            if is_linear(&t.ty) {
                return diag(
                    "linear value cannot be captured by a closure",
                    ae.line,
                    ae.col,
                );
            }
            capture_binds.push((tpl.v.args[i].0.v.clone(), t.ty.clone()));
            targs.push(t);
        }
        let exp_args = match expected {
            Some(RTy::AneFn(a, _)) => Some(a.clone()),
            _ => None,
        };
        let pnames: HashSet<String> = tpl
            .v
            .args
            .iter()
            .skip(ncaptures)
            .map(|(n, _)| n.v.clone())
            .collect();
        let mut hints: HashMap<String, RTy> = HashMap::new();
        closure_hints_stmts(&tpl.v.body, &pnames, &mut hints);
        let mut param_specs: Vec<(String, RTy)> = Vec::new();
        for (pi, (an, aty)) in tpl.v.args.iter().skip(ncaptures).enumerate() {
            let infer = matches!(&aty.v, HTy::Struct(s) if s == "__infer");
            let rt = if infer {
                exp_args
                    .as_ref()
                    .and_then(|a| a.get(pi))
                    .cloned()
                    .or_else(|| hints.get(&an.v).cloned())
                    .unwrap_or(RTy::I64)
            } else {
                self.resolve(&aty.v, aty.line, aty.col)?
            };
            param_specs.push((an.v.clone(), rt));
        }
        let mut cenv: HEnv = vec![HashMap::new()];
        for (cn, ct) in &capture_binds {
            bind(&mut cenv, cn, ct.clone(), false);
        }
        for (pn, pt) in &param_specs {
            bind(&mut cenv, pn, pt.clone(), false);
            if lookup(&cenv, pn).map(|b| is_linear(&b.ty)).unwrap_or(false) {
                return diag("closure parameter cannot be linear", l, c);
            }
        }
        let mut hs_body: Vec<HS> = Vec::new();
        let ret: RTy;
        let body = &tpl.v.body;
        let unit = RTy::Unit;
        if body.len() == 1 && matches!(&body[0].v, Stmt::Return(Some(_))) {
            let Stmt::Return(Some(e)) = &body[0].v else { unreachable!() };
            let te = self.expr(e, &mut cenv, loops)?;
            ret = te.ty.clone();
            hs_body.push(HS::Return(Some(te)));
        } else if body.is_empty() {
            ret = RTy::Unit;
        } else {
            // Compile every statement in order. Early `return`s are legal in
            // a block closure; only the final non-return statement needs to
            // establish the result type (unit unless it is a tail return).
            let mut inferred_ret: Option<RTy> = None;
            for (idx, s) in body.iter().enumerate() {
                let is_last = idx + 1 == body.len();
                match &s.v {
                    Stmt::Return(Some(e)) => {
                        let te = self.expr(e, &mut cenv, loops)?;
                        if is_last { inferred_ret = Some(te.ty.clone()); }
                        hs_body.push(HS::Return(Some(te)));
                    }
                    Stmt::Return(None) => {
                        if is_last { inferred_ret = Some(RTy::Unit); }
                        hs_body.push(HS::Return(None));
                    }
                    _ => {
                        hs_body.push(self.stmt(s, &mut cenv, &unit, loops)?);
                        if is_last {
                            // A block ending in `if`/`match` can still return a
                            // value on every path; otherwise it is unit.
                            if matches!(s.v, Stmt::If { .. } | Stmt::Match { .. }) {
                                inferred_ret = Some(match expected {
                                    Some(RTy::AneFn(_, er)) => (**er).clone(),
                                    _ => RTy::Unit,
                                });
                            } else {
                                inferred_ret = Some(RTy::Unit);
                            }
                        }
                    }
                }
            }
            ret = inferred_ret.unwrap_or(RTy::Unit);
        }
        check_linear_consumed(&cenv, l, c)?;
        if ret != RTy::Unit && !definitely_returns(&hs_body) {
            return diag("closure may reach its end without returning a value", l, c);
        }
        if let Some(RTy::AneFn(_, er)) = expected {
            if ret != **er {
                return diag(
                    format!(
                        "closure returns {}, expected {}",
                        self.show(&ret),
                        self.show(er)
                    ),
                    l,
                    c,
                );
            }
        }
        let fi = (self.base_nfns + self.extra_fns.len()) as u32;
        let mut fn_args: Vec<(String, RTy)> = capture_binds.clone();
        fn_args.extend(param_specs.iter().cloned());
        self.extra_fns.push(HFnT {
            name: format!("{name}__inst"),
            args: fn_args,
            ret: ret.clone(),
            is_reflex: false,
            det: true,
            caps: Vec::new(),
            body: hs_body,
        });
        let ni = NATIVE_NAMES
            .iter()
            .position(|n| *n == "__closure_new")
            .ok_or(()) .map_err(|_| Diag { msg: "closure native missing".into(), line: l, col: c })? as u32;
        let mut nargs = vec![HT { e: HE::I64(fi as i64), ty: RTy::I64 }];
        nargs.extend(targs);
        let ptypes: Vec<RTy> = param_specs.into_iter().map(|(_, t)| t).collect();
        Ok(HT {
            e: HE::Native(ni, nargs),
            ty: RTy::AneFn(ptypes, Box::new(ret)),
        })
    }

    fn call_closure_value(
        &mut self,
        callee: HT,
        args: &[Sp<Expr>],
        env: &mut HEnv,
        loops: usize,
        l: usize,
        c: usize,
    ) -> CResult<HT> {
        let (pargs, pret) = match &callee.ty {
            RTy::AneFn(a, r) => (a.clone(), (**r).clone()),
            other => {
                return diag(
                    format!("cannot call value of type {}", self.show(other)),
                    l,
                    c,
                )
            }
        };
        if args.len() != pargs.len() {
            return diag(
                format!("closure expects {} args, found {}", pargs.len(), args.len()),
                l,
                c,
            );
        }
        let mut targs = Vec::new();
        for (i, (want, ae)) in pargs.iter().zip(args.iter()).enumerate() {
            let t = self.expr_expected(ae, env, loops, Some(want))?;
            if &t.ty != want {
                return diag(
                    format!(
                        "closure arg {i} wants {}, found {}",
                        self.show(want),
                        self.show(&t.ty)
                    ),
                    ae.line,
                    ae.col,
                );
            }
            targs.push(t);
        }
        Ok(HT {
            e: HE::CallDyn(Box::new(callee), targs),
            ty: pret,
        })
    }

    fn unify_generic(
        &self,
        decl: &HTy,
        actual: &RTy,
        params: &[String],
        map: &mut HashMap<String, RTy>,
        l: usize,
        c: usize,
    ) -> CResult<()> {
        match decl {
            HTy::Struct(s) if params.iter().any(|p| p == s) => {
                if let Some(prev) = map.get(s) {
                    if prev != actual {
                        return diag(
                            format!(
                                "generic type `{s}` bound to both {} and {}",
                                self.show(prev),
                                self.show(actual)
                            ),
                            l,
                            c,
                        );
                    }
                } else {
                    map.insert(s.clone(), actual.clone());
                }
                Ok(())
            }
            HTy::Vec(t) => match actual {
                RTy::Vec(a) => self.unify_generic(t, a, params, map, l, c),
                _ => diag(
                    format!("generic parameter wants a vec, found {}", self.show(actual)),
                    l,
                    c,
                ),
            },
            HTy::Map(k, v) => match actual {
                RTy::Map(ka, va) => {
                    self.unify_generic(k, ka, params, map, l, c)?;
                    self.unify_generic(v, va, params, map, l, c)
                }
                _ => diag(
                    format!("generic parameter wants a map, found {}", self.show(actual)),
                    l,
                    c,
                ),
            },
            HTy::Det(t) => self.unify_generic(t, actual, params, map, l, c),
            HTy::AneFn(a, r) => match actual {
                RTy::AneFn(aa, rr) => {
                    if a.len() != aa.len() {
                        return diag("generic function arity mismatch", l, c);
                    }
                    for (x, y) in a.iter().zip(aa.iter()) {
                        self.unify_generic(x, y, params, map, l, c)?;
                    }
                    self.unify_generic(r, rr, params, map, l, c)
                }
                _ => diag("generic function type mismatch", l, c),
            },
            _ => Ok(()),
        }
    }

    fn call(
        &mut self,
        name: &str,
        pos: &[Sp<Expr>],
        env: &mut HEnv,
        loops: usize,
        l: usize,
        c: usize,
    ) -> CResult<HT> {
        // generic host fn? instantiate on demand with inferred type arguments.
        if let Some((tpl, params)) = self.generic_decls.get(name).cloned() {
            if pos.len() != tpl.v.args.len() {
                return diag(
                    format!("{name} expects {} args, found {}", tpl.v.args.len(), pos.len()),
                    l,
                    c,
                );
            }
            let mut targs = Vec::new();
            let mut map: HashMap<String, RTy> = HashMap::new();
            for ((an, aty), ae) in tpl.v.args.iter().zip(pos.iter()) {
                let actual = self.expr(ae, env, loops)?;
                self.unify_generic(&aty.v, &actual.ty, &params, &mut map, ae.line, ae.col)?;
                targs.push(actual);
                let _ = an;
            }
            let old_map = std::mem::replace(&mut self.gmap, map.clone());
            for p in &params {
                if !map.contains_key(p) {
                    self.gmap = old_map;
                    return diag(
                        format!("cannot infer generic type parameter `{p}` for `{name}`"),
                        l,
                        c,
                    );
                }
            }
            let mut want_args = Vec::new();
            for ((an, aty), actual) in tpl.v.args.iter().zip(targs.iter()) {
                let want = self.resolve(&aty.v, aty.line, aty.col)?;
                if want != actual.ty {
                    return diag(
                        format!(
                            "{name} arg {} wants {}, found {}",
                            an.v,
                            self.show(&want),
                            self.show(&actual.ty)
                        ),
                        l,
                        c,
                    );
                }
                want_args.push((an.v.clone(), want));
            }
            let ret = match &tpl.v.ret {
                Some(rt) => self.resolve(&rt.v, rt.line, rt.col)?,
                None => RTy::Unit,
            };
            let cache_key = (
                name.to_string(),
                targs
                    .iter()
                    .map(|t| self.show(&t.ty))
                    .collect::<Vec<_>>(),
            );
            if let Some(&fi) = self.generic_cache.get(&cache_key) {
                if let Some(ef) = self.generic_effects.get(&fi).cloned() {
                    for c in ef.caps {
                        self.direct_caps[self.cur_fn].push(c);
                    }
                    for c in ef.callees {
                        self.callees[self.cur_fn].insert(c);
                    }
                    if ef.stoch.is_some() && self.direct_stoch[self.cur_fn].is_none() {
                        self.direct_stoch[self.cur_fn] = ef.stoch;
                    }
                    if ef.steer.is_some() && self.direct_steering[self.cur_fn].is_none() {
                        self.direct_steering[self.cur_fn] = ef.steer;
                    }
                }
                return Ok(HT {
                    e: HE::Call(fi, targs),
                    ty: ret,
                });
            }
            // Monomorphic recursion hits `generic_cache` above. Polymorphic
            // recursion creates a new concrete instance per type; allow deep
            // finite chains and report the exact limit if a program is truly
            // non-regular (each level introduces a fresh type).
            const MAX_GENERIC_INSTANTIATION_DEPTH: usize = 128;
            if self.generic_depth >= MAX_GENERIC_INSTANTIATION_DEPTH {
                return diag(
                    format!(
                        "generic host fn instantiation depth exceeded ({MAX_GENERIC_INSTANTIATION_DEPTH}) for `{name}` — non-regular polymorphic recursion cannot be monomorphized"
                    ),
                    l,
                    c,
                );
            }
            let caps_start = self.direct_caps[self.cur_fn].len();
            let callees_before = self.callees[self.cur_fn].clone();
            let stoch_before = self.direct_stoch[self.cur_fn].clone();
            let steer_before = self.direct_steering[self.cur_fn].clone();
            let fi_idx = self.base_nfns + self.extra_fns.len();
            let fi = fi_idx as u32;
            self.generic_cache.insert(cache_key, fi);
            self.extra_fns.push(HFnT {
                name: format!("{name}__mono_{fi_idx}"),
                args: want_args.clone(),
                ret: ret.clone(),
                is_reflex: false,
                det: true,
                caps: Vec::new(),
                body: Vec::new(),
            });
            self.generic_depth += 1;
            let mut fenv: HEnv = vec![HashMap::new()];
            for (an, rt) in &want_args {
                bind(&mut fenv, an, rt.clone(), false);
            }
            let body_res = (|| -> CResult<Vec<HS>> {
                let body = self.stmts(&tpl.v.body, &mut fenv, &ret, loops)?;
                check_linear_consumed(&fenv, tpl.line, tpl.col)?;
                if ret != RTy::Unit && !definitely_returns(&body) {
                    return diag(
                        format!("{name} may reach its end without returning {}", self.show(&ret)),
                        tpl.line,
                        tpl.col,
                    );
                }
                Ok(body)
            })();
            let body = match body_res {
                Ok(b) => b,
                Err(e) => {
                    self.gmap = old_map;
                    self.generic_depth -= 1;
                    self.generic_cache.retain(|_, v| *v != fi);
                    self.extra_fns.remove(fi_idx - self.base_nfns);
                    return Err(e);
                }
            };
            let mut ef = GenEffects::default();
            ef.caps = self.direct_caps[self.cur_fn][caps_start..].to_vec();
            ef.callees = self.callees[self.cur_fn]
                .difference(&callees_before)
                .cloned()
                .collect();
            if self.direct_stoch[self.cur_fn] != stoch_before {
                ef.stoch = self.direct_stoch[self.cur_fn].clone();
            }
            if self.direct_steering[self.cur_fn] != steer_before {
                ef.steer = self.direct_steering[self.cur_fn].clone();
            }
            self.generic_effects.insert(fi, ef);
            self.generic_depth -= 1;
            self.gmap = old_map;
            self.extra_fns[fi_idx - self.base_nfns].body = body;
            return Ok(HT {
                e: HE::Call(fi, targs),
                ty: ret,
            });
        }
        // enum variant constructor: `Decision::Hold(reason)`
        if let Some((ei, vi, ptys)) = self.find_enum_variant(name) {
            if pos.len() != ptys.len() {
                return diag(
                    format!("{name} expects {} arg(s), found {}", ptys.len(), pos.len()),
                    l,
                    c,
                );
            }
            let mut targs = Vec::new();
            for (i, (want, ae)) in ptys.iter().zip(pos.iter()).enumerate() {
                let t = self.expr_expected(ae, env, loops, Some(want))?;
                if &t.ty != want {
                    return diag(
                        format!(
                            "{name} arg {i} wants {}, found {}",
                            self.show(want),
                            self.show(&t.ty)
                        ),
                        ae.line,
                        ae.col,
                    );
                }
                targs.push(t);
            }
            return Ok(HT {
                e: HE::EnumLit(ei, vi, targs),
                ty: RTy::Enum(ei),
            });
        }
        // program-typed variable — `p(x)` where p: ane(...) -> ...
        if let Some(b) = lookup(env, name) {
            if let RTy::AneFn(pargs, pret) = &b.ty {
            let (pargs, pret) = (pargs.clone(), pret.clone());
            if pos.len() != pargs.len() {
                return diag(
                    format!("{name} expects {} args, found {}", pargs.len(), pos.len()),
                    l,
                    c,
                );
            }
            if self.direct_steering[self.cur_fn].is_none() {
                self.direct_steering[self.cur_fn] =
                    Some((format!("dynamic ane call `{name}`"), l, c));
            }
            let callee = HT {
                e: HE::Var(name.to_string()),
                ty: RTy::AneFn(pargs.clone(), pret.clone()),
            };
            let mut targs = Vec::new();
            for (i, (want, ae)) in pargs.iter().zip(pos.iter()).enumerate() {
                let t = self.expr_expected(ae, env, loops, Some(want))?;
                if &t.ty != want {
                    return diag(
                        format!(
                            "{name} arg {i} wants {}, found {}",
                            self.show(want),
                            self.show(&t.ty)
                        ),
                        ae.line,
                        ae.col,
                    );
                }
                targs.push(t);
            }
            return Ok(HT {
                ty: (*pret).clone(),
                e: HE::CallDyn(Box::new(callee), targs),
            });
            }
        }

        // static trait/impl method dispatch: `recv.method(...)` was
        // desugared to `method(recv, ...)`. Select `Type::method` by the
        // receiver's declared struct/enum type. For complex receivers, probe
        // the expression once in a cloned env when no direct callable matches.
        if let Some(recv) = pos.first() {
            // Dispatch `recv.method(...)` (parser-desugared to
            // `method(recv, ...)`) for any receiver type that has an
            // `impl` block — primitives, vecs, maps, structs, and enums.
            let mut tname = match &recv.v {
                Expr::Ident(n) => lookup(env, n).map(|b| self.show(&b.ty)),
                Expr::StructLit(n, _) => Some(n.v.clone()),
                _ => None,
            };
            let mut prefirst: Option<HT> = None;
            let mut probed = false;
            let saved_caps = self.direct_caps[self.cur_fn].len();
            let saved_stoch = self.direct_stoch[self.cur_fn].clone();
            let saved_steer = self.direct_steering[self.cur_fn].clone();
            if tname.is_none()
                && !self.fns.contains_key(name)
                && !NATIVE_NAMES.iter().any(|n| *n == name)
                && !self.progs.contains_key(name)
                && !self.ext_map.contains_key(name)
                && !self.generic_decls.contains_key(name)
            {
                let mut probe_env = env.clone();
                if let Ok(t) = self.expr(recv, &mut probe_env, loops) {
                    probed = true;
                    tname = Some(self.show(&t.ty));
                    prefirst = Some(t);
                }
            }
            let target = tname.map(|tn| format!("{tn}::{name}"));
            if let Some(mangled) = target {
                if let Some(&fi) = self.fns.get(&mangled) {
                    let f = self.fndecl[fi as usize].clone();
                    if pos.len() != f.args.len() {
                        return diag(
                            format!("{mangled} expects {} args, found {}", f.args.len(), pos.len()),
                            l,
                            c,
                        );
                    }
                    self.callees[self.cur_fn].insert((fi as usize, l, c));
                    let mut targs = Vec::new();
                    for (i, ((an, aty), ae)) in f.args.iter().zip(pos.iter()).enumerate() {
                        let want = self.resolve(&aty.v, aty.line, aty.col)?;
                        let t = if i == 0 {
                            match prefirst.take() {
                                Some(t) => t,
                                None => self.expr_expected(ae, env, loops, Some(&want))?,
                            }
                        } else {
                            self.expr_expected(ae, env, loops, Some(&want))?
                        };
                        if t.ty != want {
                            return diag(
                                format!(
                                    "{mangled} arg {} wants {}, found {}",
                                    an.v,
                                    self.show(&want),
                                    self.show(&t.ty)
                                ),
                                ae.line,
                                ae.col,
                            );
                        }
                        targs.push(t);
                    }
                    let ret = match &f.ret {
                        Some(rt) => self.resolve(&rt.v, rt.line, rt.col)?,
                        None => RTy::Unit,
                    };
                    return Ok(HT {
                        e: HE::Call(fi, targs),
                        ty: ret,
                    });
                }
            }
            if probed {
                self.direct_caps[self.cur_fn].truncate(saved_caps);
                self.direct_stoch[self.cur_fn] = saved_stoch;
                self.direct_steering[self.cur_fn] = saved_steer;
            }
        }
        // host fn?
        if let Some(&fi) = self.fns.get(name) {
            let f = self.fndecl[fi as usize].clone();
            if pos.len() != f.args.len() {
                return diag(
                    format!("{name} expects {} args, found {}", f.args.len(), pos.len()),
                    l,
                    c,
                );
            }
            self.callees[self.cur_fn].insert((fi as usize, l, c));
            let mut targs = Vec::new();
            for ((an, aty), ae) in f.args.iter().zip(pos.iter()) {
                let want = self.resolve(&aty.v, aty.line, aty.col)?;
                let t = self.expr_expected(ae, env, loops, Some(&want))?;
                if t.ty != want {
                    return diag(
                        format!(
                            "{name} arg {} wants {}, found {}",
                            an.v,
                            self.show(&want),
                            self.show(&t.ty)
                        ),
                        ae.line,
                        ae.col,
                    );
                }
                targs.push(t);
            }
            let ret = match &f.ret {
                Some(rt) => self.resolve(&rt.v, rt.line, rt.col)?,
                None => RTy::Unit,
            };
            return Ok(HT {
                e: HE::Call(fi, targs),
                ty: ret,
            });
        }
        // extern fn bound from Rust or Swift?
        if let Some(&ei) = self.ext_map.get(name) {
            let ext = self.externs[ei as usize].clone();
            if pos.len() != ext.args.len() {
                return diag(
                    format!(
                        "{name} expects {} args, found {}",
                        ext.args.len(),
                        pos.len()
                    ),
                    l,
                    c,
                );
            }
            for cap in &ext.caps {
                self.direct_caps[self.cur_fn].push((cap.clone(), l, c));
            }
            if !ext.det && self.direct_stoch[self.cur_fn].is_none() {
                self.direct_stoch[self.cur_fn] = Some((name.to_string(), l, c));
            }
            let mut targs = Vec::new();
            for (i, (want, ae)) in ext.args.iter().zip(pos.iter()).enumerate() {
                let t = self.expr_expected(ae, env, loops, Some(want))?;
                if &t.ty != want {
                    return diag(
                        format!(
                            "{name} arg {i} wants {}, found {}",
                            self.show(want),
                            self.show(&t.ty)
                        ),
                        ae.line,
                        ae.col,
                    );
                }
                targs.push(t);
            }
            return Ok(HT {
                e: HE::CallExt(ei, targs),
                ty: ext.ret,
            });
        }
        // ane program — first-class value called directly.
        if let Some(&(pi, ref pargs, ref pret)) = self.progs.get(name) {
            let (pargs, pret) = (pargs.clone(), pret.clone());
            if pos.len() != pargs.len() {
                return diag(
                    format!("{name} expects {} args, found {}", pargs.len(), pos.len()),
                    l,
                    c,
                );
            }
            if self.direct_steering[self.cur_fn].is_none() {
                self.direct_steering[self.cur_fn] = Some((format!("ane dispatch `{name}`"), l, c));
            }
            let mut targs = Vec::new();
            for (i, (want, ae)) in pargs.iter().zip(pos.iter()).enumerate() {
                let t = self.expr_expected(ae, env, loops, Some(want))?;
                if &t.ty != want {
                    return diag(
                        format!(
                            "{name} arg {i} wants {}, found {}",
                            self.show(want),
                            self.show(&t.ty)
                        ),
                        ae.line,
                        ae.col,
                    );
                }
                targs.push(t);
            }
            return Ok(HT {
                e: HE::CallAne(pi, targs),
                ty: pret,
            });
        }
        // native?
        if let Some(ni) = NATIVE_NAMES.iter().position(|n| *n == name) {
            let mut targs = Vec::new();
            for a in pos {
                targs.push(self.expr(a, env, loops)?);
            }
            for cap in native_caps(name) {
                self.direct_caps[self.cur_fn].push((cap.to_string(), l, c));
            }
            if native_is_stoch(name) && self.direct_stoch[self.cur_fn].is_none() {
                self.direct_stoch[self.cur_fn] = Some((name.to_string(), l, c));
            }
            if matches!(name, "migrate" | "die") && self.direct_steering[self.cur_fn].is_none() {
                self.direct_steering[self.cur_fn] = Some((name.to_string(), l, c));
            }
            let ty = self.native_ret(name, &targs, pos, l, c)?;
            return Ok(HT {
                e: HE::Native(ni as u32, targs),
                ty,
            });
        }
        diag(format!("unknown function {name:?}"), l, c)
    }

    fn native_ret(
        &self,
        name: &str,
        args: &[HT],
        pos: &[Sp<Expr>],
        l: usize,
        c: usize,
    ) -> CResult<RTy> {
        let arity = |n: usize| -> CResult<()> {
            if args.len() != n {
                diag(
                    format!("{name} expects {n} args, found {}", args.len()),
                    l,
                    c,
                )
            } else {
                Ok(())
            }
        };
        match name {
            "print" => Ok(RTy::Unit),
            "str" => {
                arity(1)?;
                Ok(RTy::Str)
            }
            "len" => {
                arity(1)?;
                match &args[0].ty {
                    RTy::Vec(_) | RTy::Map(_, _) | RTy::Str | RTy::Tensor(_) => Ok(RTy::I64),
                    t => diag(format!("len on {}", self.show(t)), l, c),
                }
            }
            "push" => {
                arity(2)?;
                match &args[0].ty {
                    RTy::Vec(t) if **t == args[1].ty => Ok(RTy::Unit),
                    _ => diag("push(vec<T>, T) expected", l, c),
                }
            }
            "argmax" => {
                arity(1)?;
                match &args[0].ty {
                    RTy::Tensor(t) if t.dims.len() == 1 => Ok(RTy::I64),
                    _ => diag("argmax needs a rank-1 tensor", l, c),
                }
            }
            "i64" => {
                arity(1)?;
                match &args[0].ty {
                    RTy::I64 | RTy::U32 | RTy::U64 | RTy::I128 | RTy::U128 | RTy::F64 | RTy::Bool | RTy::Token => Ok(RTy::I64),
                    t => diag(format!("i64() on {}", self.show(t)), l, c),
                }
            }
            "f64" => {
                arity(1)?;
                match &args[0].ty {
                    RTy::I64 | RTy::U32 | RTy::U64 | RTy::I128 | RTy::U128 | RTy::F64 => Ok(RTy::F64),
                    t => diag(format!("f64() on {}", self.show(t)), l, c),
                }
            }
            "onehot" | "causal" | "rope_cos" | "rope_sin" => {
                arity(2)?;
                if args[0].ty != RTy::I64 {
                    return diag(format!("{name}'s first arg must be i64"), l, c);
                }
                let n = match &pos[1].v {
                    Expr::Int(n) => *n,
                    _ => {
                        return diag(
                            format!("{name}'s size must be a literal — tensor shapes are static"),
                            pos[1].line,
                            pos[1].col,
                        )
                    }
                };
                if n <= 0 {
                    return diag(
                        format!("{name} size must be positive"),
                        pos[1].line,
                        pos[1].col,
                    );
                }
                Ok(RTy::Tensor(CTy {
                    dt: DType::F16,
                    dims: vec![n],
                }))
            }
            "zeros" => {
                arity(1)?;
                let n = match &pos[0].v {
                    Expr::Int(n) => *n,
                    _ => {
                        return diag(
                            "zeros's size must be a literal — tensor shapes are static",
                            pos[0].line,
                            pos[0].col,
                        )
                    }
                };
                Ok(RTy::Tensor(CTy {
                    dt: DType::F16,
                    dims: vec![n],
                }))
            }
            "zeros_i64" => {
                arity(1)?;
                let n = match &pos[0].v {
                    Expr::Int(n) => *n,
                    _ => {
                        return diag(
                            "zeros_i64's size must be a literal — tensor shapes are static",
                            pos[0].line,
                            pos[0].col,
                        )
                    }
                };
                Ok(RTy::Tensor(CTy {
                    dt: DType::I64,
                    dims: vec![n],
                }))
            }
            "self_token" => {
                arity(0)?;
                Ok(RTy::Token)
            }
            "witness" => {
                arity(2)?;
                if args[0].ty != RTy::Str {
                    return diag("witness(tag: str, val)", l, c);
                }
                Ok(RTy::Unit)
            }
            "die" => {
                arity(0)?;
                Ok(RTy::Unit)
            }
            "migrate" => {
                arity(1)?;
                if args[0].ty != RTy::Str {
                    return diag("migrate(path: str)", l, c);
                }
                Ok(RTy::Unit)
            }
            "rand" => {
                arity(0)?;
                Ok(RTy::F64)
            }
            "has" => {
                arity(2)?;
                match &args[0].ty {
                    RTy::Map(kt, _) if **kt == args[1].ty => Ok(RTy::Bool),
                    _ => diag("has(map<K, V>, K) expected", l, c),
                }
            }
            "keys" => {
                arity(1)?;
                match &args[0].ty {
                    RTy::Map(kt, _) => Ok(RTy::Vec(kt.clone())),
                    _ => diag("keys(map<K, V>) expected", l, c),
                }
            }
            "contains" => {
                arity(2)?;
                if args[0].ty != RTy::Str || args[1].ty != RTy::Str {
                    return diag("contains(s: str, sub: str) expected", l, c);
                }
                Ok(RTy::Bool)
            }
            "split" => {
                arity(2)?;
                if args[0].ty != RTy::Str || args[1].ty != RTy::Str {
                    return diag("split(s: str, sep: str) expected", l, c);
                }
                Ok(RTy::Vec(Box::new(RTy::Str)))
            }
            "slice_str" => {
                arity(3)?;
                if args[0].ty != RTy::Str || args[1].ty != RTy::I64 || args[2].ty != RTy::I64 {
                    return diag("slice_str(s: str, lo: i64, hi: i64) expected", l, c);
                }
                Ok(RTy::Str)
            }
            "sha256" | "parse_num" => {
                arity(1)?;
                if args[0].ty != RTy::Str {
                    return diag(format!("{name}(s: str) expected"), l, c);
                }
                Ok(if name == "sha256" { RTy::Str } else { RTy::F64 })
            }
            "ckpt" => {
                arity(1)?;
                if args[0].ty != RTy::Str {
                    return diag("ckpt(path: str)", l, c);
                }
                Ok(RTy::Unit)
            }
            "dfa_compile" => {
                arity(1)?;
                if args[0].ty != RTy::Vec(Box::new(RTy::Str)) {
                    return diag("dfa_compile(patterns: [str]) expected", l, c);
                }
                Ok(RTy::Dfa)
            }
            "dfa_scan" => {
                arity(2)?;
                if args[0].ty != RTy::Dfa || args[1].ty != RTy::Str {
                    return diag("dfa_scan(machine: dfa, text: str) expected", l, c);
                }
                Ok(RTy::I64)
            }
            "quorum" => {
                arity(2)?;
                let vote_si = self
                    .structs
                    .iter()
                    .position(|(n, _)| n == "Vote")
                    .unwrap_or(0) as u32;
                let qv_si = self
                    .structs
                    .iter()
                    .position(|(n, _)| n == "QuorumVerdict")
                    .unwrap_or(1) as u32;
                if args[0].ty != RTy::Str || args[1].ty != RTy::Vec(Box::new(RTy::Struct(vote_si)))
                {
                    return diag("quorum(topic: str, votes: [Vote]) expected", l, c);
                }
                Ok(RTy::Struct(qv_si))
            }
            "propose_patch" => {
                arity(4)?;
                if args.iter().any(|a| a.ty != RTy::Str) {
                    return diag(
                        "propose_patch(target: str, old: str, new: str, reason: str) expected",
                        l,
                        c,
                    );
                }
                let dec_ei = self
                    .enums
                    .iter()
                    .position(|(n, _)| n == "Decision")
                    .unwrap_or(1) as u32;
                Ok(RTy::Enum(dec_ei))
            }
            "erase" => {
                arity(2)?;
                if args[0].ty != RTy::Str || args[1].ty != RTy::Str {
                    return diag("erase(subject: str, payload: str) expected", l, c);
                }
                Ok(RTy::Str)
            }
            "read_file" | "cortex_ask" => {
                arity(1)?;
                if args[0].ty != RTy::Str {
                    return diag(format!("{name}(arg: str) expected"), l, c);
                }
                Ok(RTy::Str)
            }
            "write_file" => {
                arity(2)?;
                if args[0].ty != RTy::Str || args[1].ty != RTy::Str {
                    return diag("write_file(path: str, content: str) expected", l, c);
                }
                Ok(RTy::Unit)
            }
            "write_bytes" => {
                arity(2)?;
                if args[0].ty != RTy::Str
                    || args[1].ty != RTy::Vec(Box::new(RTy::I64))
                {
                    return diag("write_bytes(path: str, bytes: [i64]) expected", l, c);
                }
                Ok(RTy::Unit)
            }
            "write_safetensors_i64" => {
                arity(4)?;
                if args[0].ty != RTy::Str
                    || args[1].ty != RTy::Str
                    || args[2].ty != RTy::Vec(Box::new(RTy::I64))
                    || args[3].ty != RTy::Vec(Box::new(RTy::I64))
                {
                    return diag(
                        "write_safetensors_i64(path: str, tensor: str, shape: [i64], data: [i64]) expected",
                        l,
                        c,
                    );
                }
                Ok(RTy::Unit)
            }
            "read_safetensors_i64" => {
                arity(2)?;
                if args[0].ty != RTy::Str || args[1].ty != RTy::Str {
                    return diag(
                        "read_safetensors_i64(path: str, tensor: str) expected",
                        l,
                        c,
                    );
                }
                Ok(RTy::Vec(Box::new(RTy::I64)))
            }
            "zeros_i64n" => {
                arity(1)?;
                let dims: Vec<i64> = match &pos[0].v {
                    Expr::VecLit(items) => {
                        let mut ds = Vec::new();
                        for it in items {
                            match &it.v {
                                Expr::Int(n) if *n > 0 => ds.push(*n),
                                _ => {
                                    return diag(
                                        "zeros_i64n shape must be a literal [i64] list of positive dims",
                                        l,
                                        c,
                                    )
                                }
                            }
                        }
                        if ds.is_empty() {
                            return diag(
                                "zeros_i64n shape must be a literal [i64] list of positive dims",
                                l,
                                c,
                            );
                        }
                        ds
                    }
                    _ => {
                        return diag(
                            "zeros_i64n shape must be a literal [i64] list of positive dims",
                            l,
                            c,
                        )
                    }
                };
                Ok(RTy::Tensor(CTy {
                    dt: DType::I64,
                    dims,
                }))
            }
            "inspect" | "dissect" => {
                arity(1)?;
                if args[0].ty != RTy::Str {
                    return diag(format!("{name}(path: str) expected"), l, c);
                }
                Ok(RTy::Str)
            }
            "mach_strings" => {
                arity(2)?;
                if args[0].ty != RTy::Str || args[1].ty != RTy::I64 {
                    return diag("mach_strings(path: str, min: i64) expected", l, c);
                }
                Ok(RTy::Vec(Box::new(RTy::Str)))
            }
            "hunt" | "disasm_at" => {
                arity(2)?;
                if args[0].ty != RTy::Str || args[1].ty != RTy::Str {
                    return diag(format!("{name}(path: str, arg: str) expected"), l, c);
                }
                Ok(RTy::Vec(Box::new(RTy::Str)))
            }
            "dyld_list" => {
                arity(1)?;
                if args[0].ty != RTy::Str {
                    return diag("dyld_list(grep: str) expected", l, c);
                }
                Ok(RTy::Vec(Box::new(RTy::Str)))
            }
            "dyld_carve" => {
                arity(2)?;
                if args[0].ty != RTy::Str || args[1].ty != RTy::Str {
                    return diag("dyld_carve(name: str, out: str) expected", l, c);
                }
                Ok(RTy::Str)
            }
            "bin_diff" => {
                arity(2)?;
                if args[0].ty != RTy::Str || args[1].ty != RTy::Str {
                    return diag("bin_diff(old: str, new: str) expected", l, c);
                }
                Ok(RTy::Str)
            }
            "bitand" | "bitor" | "bitxor" | "shl" | "shr" | "rotl" | "ror" => {
                arity(2)?;
                if args[0].ty != RTy::I64 || args[1].ty != RTy::I64 {
                    return diag(format!("{name}(a: i64, b: i64) expected"), l, c);
                }
                Ok(RTy::I64)
            }
            "ancilla" => {
                arity(0)?;
                Ok(RTy::Qubit)
            }
            "uncompute" => {
                arity(1)?;
                if args[0].ty != RTy::Qubit {
                    return diag("uncompute(q: Qubit) expected", l, c);
                }
                Ok(RTy::Unit)
            }
            "measure" => {
                arity(1)?;
                if args[0].ty != RTy::Qubit {
                    return diag("measure(q: Qubit) expected", l, c);
                }
                Ok(RTy::I64)
            }
            "x" | "h" | "z" | "s" | "sdg" | "t" | "tdg" => {
                arity(1)?;
                if args[0].ty != RTy::Qubit {
                    return diag(format!("{name}(q: Qubit) expected"), l, c);
                }
                Ok(RTy::Qubit)
            }
            "cx" => {
                arity(2)?;
                if args[0].ty != RTy::Qubit || args[1].ty != RTy::Qubit {
                    return diag("cx(ctrl: Qubit, tgt: Qubit) expected", l, c);
                }
                Ok(RTy::QReg(2))
            }
            "qreg_x" | "qreg_h" | "qreg_z" | "qreg_s" | "qreg_sdg" | "qreg_t" | "qreg_tdg" => {
                arity(1)?;
                match &args[0].ty {
                    RTy::QReg(n) => Ok(RTy::QReg(*n)),
                    t => diag(format!("{name}(r: QReg<N>) expected, found {}", self.show(t)), l, c),
                }
            }
            "qreg_cx" => {
                arity(3)?;
                let n = match &args[0].ty {
                    RTy::QReg(n) => *n,
                    t => {
                        return diag(
                            format!("qreg_cx(r: QReg<N>, ctrl, tgt) expected, found {}", self.show(t)),
                            l,
                            c,
                        )
                    }
                };
                if args[1].ty != RTy::I64 || args[2].ty != RTy::I64 {
                    return diag("qreg_cx indices must be i64", l, c);
                }
                for (i, p) in pos.iter().enumerate().skip(1) {
                    if let Expr::Int(v) = &p.v {
                        if *v < 0 || *v >= n as i64 {
                            return diag(
                                format!("qreg_cx index {v} out of bounds for QReg<{n}>"),
                                p.line,
                                p.col,
                            );
                        }
                    }
                    let _ = i;
                }
                Ok(RTy::QReg(n))
            }
            "qreg_measure" => {
                arity(2)?;
                let n = match &args[0].ty {
                    RTy::QReg(n) => *n,
                    t => {
                        return diag(
                            format!("qreg_measure(r: QReg<N>, idx) expected, found {}", self.show(t)),
                            l,
                            c,
                        )
                    }
                };
                if args[1].ty != RTy::I64 {
                    return diag("qreg_measure index must be i64", l, c);
                }
                if let Expr::Int(v) = &pos[1].v {
                    if *v < 0 || *v >= n as i64 {
                        return diag(
                            format!("qreg_measure index {v} out of bounds for QReg<{n}>"),
                            pos[1].line,
                            pos[1].col,
                        );
                    }
                }
                Ok(RTy::I64)
            }
            _ => diag(format!("unknown native {name}"), l, c),
        }
    }

    /// Build a boolean condition and binding list for a nested pattern
    /// against an already-evaluated value `recv`. Supports literals, ranges,
    /// wildcards, bindings, struct destructuring, and or-patterns without
    /// bindings.
    fn pattern_cond(
        &self,
        recv: &HT,
        pat: &Pat,
        binds: &mut Vec<(String, RTy, HT)>,
        l: usize,
        c: usize,
    ) -> CResult<Option<HT>> {
        let eq = |a: HT, b: HT| HT {
            e: HE::Bin(BinOp::Eq, Box::new(a), Box::new(b)),
            ty: RTy::Bool,
        };
        match pat {
            Pat::Wildcard(..) => Ok(None),
            Pat::Binding(name) => {
                binds.push((name.v.clone(), recv.ty.clone(), recv.clone()));
                Ok(None)
            }
            Pat::LitInt(n) => {
                if recv.ty != RTy::I64 {
                    return diag("integer pattern on non-i64 value", l, c);
                }
                Ok(Some(eq(
                    recv.clone(),
                    HT { e: HE::I64(*n), ty: RTy::I64 },
                )))
            }
            Pat::LitBool(b) => {
                if recv.ty != RTy::Bool {
                    return diag("bool pattern on non-bool value", l, c);
                }
                Ok(Some(eq(
                    recv.clone(),
                    HT { e: HE::Bool(*b), ty: RTy::Bool },
                )))
            }
            Pat::LitStr(s) => {
                if recv.ty != RTy::Str {
                    return diag("string pattern on non-str value", l, c);
                }
                Ok(Some(eq(
                    recv.clone(),
                    HT { e: HE::Str(s.clone()), ty: RTy::Str },
                )))
            }
            Pat::Range { lo, hi, inclusive } => {
                if recv.ty != RTy::I64 {
                    return diag("range pattern on non-i64 value", l, c);
                }
                let mut cond: Option<HT> = None;
                if let Some(lo) = lo {
                    let c1 = HT {
                        e: HE::Bin(
                            BinOp::Ge,
                            Box::new(recv.clone()),
                            Box::new(HT { e: HE::I64(*lo), ty: RTy::I64 }),
                        ),
                        ty: RTy::Bool,
                    };
                    cond = Some(c1);
                }
                if let Some(hi) = hi {
                    let c2 = HT {
                        e: HE::Bin(
                            if *inclusive { BinOp::Le } else { BinOp::Lt },
                            Box::new(recv.clone()),
                            Box::new(HT { e: HE::I64(*hi), ty: RTy::I64 }),
                        ),
                        ty: RTy::Bool,
                    };
                    cond = Some(match cond {
                        Some(prev) => HT {
                            e: HE::Bin(BinOp::And, Box::new(prev), Box::new(c2)),
                            ty: RTy::Bool,
                        },
                        None => c2,
                    });
                }
                Ok(cond)
            }
            Pat::Struct { name, fields } => {
                let si = match &recv.ty {
                    RTy::Struct(si) => *si as usize,
                    other => {
                        return diag(
                            format!("struct pattern on non-struct value {}", self.show(other)),
                            l,
                            c,
                        )
                    }
                };
                let sdef = self.structs[si].clone();
                if !name.v.is_empty() && name.v != sdef.0 && name.v.rsplit("::").next() != Some(sdef.0.as_str()) {
                    return diag(
                        format!("struct pattern `{}` does not match {}", name.v, sdef.0),
                        l,
                        c,
                    );
                }
                let mut cond: Option<HT> = None;
                for (fname, fpat) in fields {
                    let fi = sdef
                        .1
                        .iter()
                        .position(|(n, _)| n == &fname.v)
                        .ok_or(())
                        .map_err(|_| Diag {
                            msg: format!("struct {} has no field {}", sdef.0, fname.v),
                            line: fname.line,
                            col: fname.col,
                        })?;
                    let fty = sdef.1[fi].1.clone();
                    let fval = HT {
                        e: HE::Field(Box::new(recv.clone()), fi as u32),
                        ty: fty,
                    };
                    if let Some(fc) = self.pattern_cond(&fval, fpat, binds, l, c)? {
                        cond = Some(match cond {
                            Some(prev) => HT {
                                e: HE::Bin(BinOp::And, Box::new(prev), Box::new(fc)),
                                ty: RTy::Bool,
                            },
                            None => fc,
                        });
                    }
                }
                Ok(cond)
            }
            Pat::Or(alts) => {
                let mut cond: Option<HT> = None;
                let mut all_binds: Option<Vec<(String, RTy, HT)>> = None;
                for alt in alts {
                    let mut ab = Vec::new();
                    let ac = self.pattern_cond(recv, alt, &mut ab, l, c)?;
                    if !ab.is_empty() {
                        return diag("or-pattern alternatives cannot bind variables", l, c);
                    }
                    if all_binds.is_none() { all_binds = Some(ab); }
                    if let Some(c1) = ac {
                        cond = Some(match cond {
                            Some(prev) => HT {
                                e: HE::Bin(BinOp::Or, Box::new(prev), Box::new(c1)),
                                ty: RTy::Bool,
                            },
                            None => c1,
                        });
                    } else {
                        return Ok(None);
                    }
                }
                Ok(cond)
            }
            Pat::Variant { name, .. } => diag(
                format!(
                    "nested enum variant pattern `{}` is only supported at the top level of a match on that enum",
                    name.v
                ),
                l,
                c,
            ),
        }
    }

    fn stmts(
        &mut self,
        body_in: &[Sp<Stmt>],
        env: &mut HEnv,
        ret: &RTy,
        loops: usize,
    ) -> CResult<Vec<HS>> {
        let mut body: Vec<Sp<Stmt>> = body_in.to_vec();
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < body.len() {
            let s = body[i].clone();
            // `let x = e?` — try/propagate. Desugars continuation-style:
            //   match e { Enum::Ok(x) => { <rest of block> },
            //             Enum::Err(__e) => { return Enum::Err(__e) } }
            // the let-name binds in the Ok arm, so everything after the
            // `?` sees it — the flat let-else scope, expressed with the
            // existing match machinery.
            if let Stmt::Let {
                name,
                expr,
                mutable,
                ..
            } = &s.v
            {
                if let Expr::Try(inner) = &expr.v {
                    let te = self.expr(inner, env, loops)?;
                    let ei = match te.ty {
                        RTy::Enum(ei) => ei as usize,
                        _ => {
                            return diag(
                                format!(
                                    "`?` needs a Result-style enum (Ok/Err), found {}",
                                    self.show(&te.ty)
                                ),
                                expr.line,
                                expr.col,
                            )
                        }
                    };
                    if *ret != RTy::Enum(ei as u32) {
                        return diag(
                            format!(
                                "`?` propagates {} but this fn returns {}",
                                self.show(&te.ty),
                                self.show(ret)
                            ),
                            expr.line,
                            expr.col,
                        );
                    }
                    let (ename, variants) = self.enums[ei].clone();
                    let ok_vi = variants.iter().position(|(v, _)| v == "Ok");
                    let err_vi = variants.iter().position(|(v, _)| v == "Err");
                    let (Some(ok_vi), Some(err_vi)) = (ok_vi, err_vi) else {
                        return diag(
                            format!("enum {ename} needs Ok and Err variants for `?`"),
                            expr.line,
                            expr.col,
                        );
                    };
                    if variants[ok_vi].1.len() != 1 || variants[err_vi].1.len() != 1 {
                        return diag(
                            format!("`?` needs {ename}::Ok/Err to each carry one payload"),
                            expr.line,
                            expr.col,
                        );
                    }
                    let ok_ty = variants[ok_vi].1[0].clone();
                    let err_ty = variants[err_vi].1[0].clone();
                    let err_expr = HT {
                        e: HE::EnumLit(
                            ei as u32,
                            err_vi as u32,
                            vec![HT {
                                e: HE::Var("__try_e".into()),
                                ty: err_ty.clone(),
                            }],
                        ),
                        ty: RTy::Enum(ei as u32),
                    };
                    // the continuation checks inside the Ok arm's
                    // scope — the let-name is bound there.
                    env.push(HashMap::new());
                    bind(env, &name.v, ok_ty.clone(), *mutable);
                    let cont = self.stmts(&body[i + 1..], env, ret, loops)?;
                    pop_scope_checked(env, name.line, name.col)?;
                    out.push(HS::Match {
                        expr: te,
                        arms: vec![
                            (Some(ok_vi as u32), vec![(name.v.clone(), ok_ty)], cont),
                            (
                                Some(err_vi as u32),
                                vec![("__try_e".into(), err_ty)],
                                vec![HS::Return(Some(err_expr))],
                            ),
                        ],
                    });
                    return Ok(out);
                }
            }
            let mut tmp = format!("__try_v{}", self.try_seq);
            while lookup(env, &tmp).is_some() {
                self.try_seq += 1;
                tmp = format!("__try_v{}", self.try_seq);
            }
            if let Some(try_expr) = hoist_try_in_stmt(&mut body[i], &tmp) {
                self.try_seq += 1;
                let l = try_expr.line;
                let c = try_expr.col;
                let synthetic = sp(
                    Stmt::Let {
                        name: sp(tmp, l, c),
                        hty: None,
                        ty: None,
                        mutable: false,
                        expr: try_expr,
                    },
                    l,
                    c,
                );
                body.insert(i, synthetic);
                continue;
            }
            out.push(self.stmt(&body[i], env, ret, loops)?);
            i += 1;
        }
        Ok(out)
    }

    fn stmt(&mut self, s: &Sp<Stmt>, env: &mut HEnv, ret: &RTy, loops: usize) -> CResult<HS> {
        let (l, c) = (s.line, s.col);
        match &s.v {
            Stmt::Let {
                name,
                hty,
                ty,
                mutable,
                expr,
            } => {
                if ty.is_some() {
                    return diag(
                        "tensor annotation inside a host fn — use host types (i64, f16[N], ...)",
                        name.line,
                        name.col,
                    );
                }
                // `let xs: [i64] = []` — the annotation reaches the
                // empty-literal before inference does.
                if let (Some(ht), Expr::VecLit(items)) = (hty, &expr.v) {
                    if items.is_empty() {
                        let want = self.resolve(&ht.v, ht.line, ht.col)?;
                        if let RTy::Vec(_) = want {
                            bind(env, &name.v, want.clone(), *mutable);
                            return Ok(HS::Let {
                                name: name.v.clone(),
                                mutable: *mutable,
                                expr: HT {
                                    e: HE::VecLit(vec![]),
                                    ty: want,
                                },
                            });
                        }
                    }
                }
                // `let m: {str: i64} = {}` — empty map literal with annotation.
                if let (Some(ht), Expr::MapLit(items)) = (hty, &expr.v) {
                    if items.is_empty() {
                        let want = self.resolve(&ht.v, ht.line, ht.col)?;
                        if let RTy::Map(_, _) = want {
                            bind(env, &name.v, want.clone(), *mutable);
                            return Ok(HS::Let {
                                name: name.v.clone(),
                                mutable: *mutable,
                                expr: HT {
                                    e: HE::MapLit(vec![]),
                                    ty: want,
                                },
                            });
                        }
                    }
                }
                let expected = match hty {
                    Some(ht) => Some(self.resolve(&ht.v, ht.line, ht.col)?),
                    None => None,
                };
                let te = self.expr_expected(expr, env, loops, expected.as_ref())?;
                if let Some(ht) = hty {
                    let want = expected.clone().unwrap();
                    if want != te.ty {
                        return diag(
                            format!(
                                "{}: declared {} but expression is {}",
                                name.v,
                                self.show(&want),
                                self.show(&te.ty)
                            ),
                            ht.line,
                            ht.col,
                        );
                    }
                }
                if is_linear(&te.ty) && *mutable {
                    return diag(
                        format!(
                            "linear value `{}` is move-only — declare it with `let`, not `var`",
                            name.v
                        ),
                        l,
                        c,
                    );
                }
                bind(env, &name.v, te.ty.clone(), *mutable);
                Ok(HS::Let {
                    name: name.v.clone(),
                    mutable: *mutable,
                    expr: te,
                })
            }
            Stmt::Assign { name, op, expr } => {
                let bind = lookup(env, &name.v).cloned().ok_or(()).map_err(|_| Diag {
                    msg: format!("assignment to undeclared {}", name.v),
                    line: name.line,
                    col: name.col,
                })?;
                let vty = bind.ty;
                if is_linear(&vty) {
                    return diag(
                        format!(
                            "linear value `{}` is move-only — reassignment would drop it",
                            name.v
                        ),
                        l,
                        c,
                    );
                }
                if bind.moved {
                    return diag(format!("use after move: `{}` was consumed", name.v), l, c);
                }
                if !bind.mutable {
                    return diag(
                        format!("{} is immutable — declare it with `var`", name.v),
                        name.line,
                        name.col,
                    );
                }
                let te = self.expr(expr, env, loops)?;
                if te.ty != vty {
                    return diag(
                        format!(
                            "assign: {} is {}, expr is {}",
                            name.v,
                            self.show(&vty),
                            self.show(&te.ty)
                        ),
                        l,
                        c,
                    );
                }
                match op {
                    AssignOp::Set => {}
                    AssignOp::Add => match vty {
                        RTy::I64 | RTy::U32 | RTy::U64 | RTy::I128 | RTy::U128 | RTy::F64 | RTy::Str | RTy::Tensor(_) => {}
                        _ => return diag("+= needs numeric/str/tensor", l, c),
                    },
                    AssignOp::Xor => match vty {
                        RTy::I64 | RTy::U32 | RTy::U64 | RTy::I128 | RTy::U128 | RTy::Tensor(_) => {}
                        _ => return diag("^= needs integer/tensor", l, c),
                    },
                    _ => match vty {
                        RTy::I64 | RTy::U32 | RTy::U64 | RTy::I128 | RTy::U128 | RTy::F64 | RTy::Tensor(_) => {}
                        _ => return diag("compound assignment needs numeric/tensor", l, c),
                    },
                }
                Ok(HS::Assign {
                    name: name.v.clone(),
                    op: *op,
                    expr: te,
                })
            }
            Stmt::Store { target, op, expr } => {
                if *op != AssignOp::Set {
                    return diag("store targets support `=` — write the compound form", l, c);
                }
                let st = match &target.v {
                    Expr::Index(b, idxs) => {
                        if idxs.len() != 1 {
                            return diag("store indexing takes one index", l, c);
                        }
                        let idx = match &idxs[0].v {
                            Index::Expr(ie) => ie.clone(),
                            Index::Range(..) => return diag("host slices aren't supported", l, c),
                        };
                        let tb = self.expr(b, env, loops)?;
                        let ti = self.expr(&idx, env, loops)?;
                        match &tb.ty {
                            RTy::Map(kt, _) => {
                                if ti.ty != **kt {
                                    return diag(
                                        format!(
                                            "map key must be {}, found {}",
                                            self.show(kt),
                                            self.show(&ti.ty)
                                        ),
                                        l,
                                        c,
                                    );
                                }
                                StoreT::Index(tb, ti)
                            }
                            RTy::Vec(_) | RTy::Tensor(_) => {
                                if ti.ty != RTy::I64 {
                                    return diag("index must be i64", l, c);
                                }
                                StoreT::Index(tb, ti)
                            }
                            _ => return diag("can only store into vecs, maps, and tensors", l, c),
                        }
                    }
                    Expr::Field(b, f) => {
                        let tb = self.expr(b, env, loops)?;
                        match &tb.ty {
                            RTy::Struct(si) => {
                                let decl = &self.structs[*si as usize].1;
                                let fi =
                                    decl.iter().position(|(n, _)| n == &f.v).ok_or(()).map_err(
                                        |_| Diag {
                                            msg: format!("no field {}", f.v),
                                            line: f.line,
                                            col: f.col,
                                        },
                                    )?;
                                StoreT::Field(tb, fi as u32)
                            }
                            _ => return diag("field stores need a struct", l, c),
                        }
                    }
                    _ => return diag("store target must be `v[i]` or `s.f`", l, c),
                };
                let te = self.expr(expr, env, loops)?;
                // check the stored type matches the slot type
                let want = match &st {
                    StoreT::Index(tb, _) => match &tb.ty {
                        RTy::Vec(t) => (**t).clone(),
                        RTy::Map(_, vt) => (**vt).clone(),
                        RTy::Tensor(_) => RTy::F64,
                        _ => unreachable!(),
                    },
                    StoreT::Field(tb, fi) => match &tb.ty {
                        RTy::Struct(si) => self.structs[*si as usize].1[*fi as usize].1.clone(),
                        _ => unreachable!(),
                    },
                };
                if te.ty != want {
                    return diag(
                        format!(
                            "store wants {}, found {}",
                            self.show(&want),
                            self.show(&te.ty)
                        ),
                        expr.line,
                        expr.col,
                    );
                }
                Ok(HS::Store {
                    target: st,
                    expr: te,
                })
            }
            Stmt::If { cond, then, els } => {
                let tc = self.expr(cond, env, loops)?;
                if tc.ty != RTy::Bool {
                    return diag(
                        format!("if needs bool, found {}", self.show(&tc.ty)),
                        cond.line,
                        cond.col,
                    );
                }
                let before = env.clone();
                env.push(HashMap::new());
                let t = self.stmts(then, env, ret, loops)?;
                pop_scope_checked(env, l, c)?;
                let then_env = env.clone();
                *env = before.clone();
                env.push(HashMap::new());
                let e = self.stmts(els, env, ret, loops)?;
                pop_scope_checked(env, l, c)?;
                let else_env = env.clone();
                merge_if_linear(&before, &then_env, &else_env, env, l, c)?;
                Ok(HS::If {
                    cond: tc,
                    then: t,
                    els: e,
                })
            }
            Stmt::Match { expr, arms } => {
                let te = self.expr(expr, env, loops)?;
                let before = env.clone();
                if let RTy::Enum(ei) = te.ty.clone() {
                    let ei = ei as usize;
                    let (ename, variants) = self.enums[ei].clone();
                    let mut covered = HashSet::new();
                    let mut has_wild = false;
                    let mut tarms = Vec::new();
                    for (pat, body) in arms {
                        let mut leaves = Vec::new();
                        flatten_pat(pat, &mut leaves);
                        for leaf in leaves {
                            match leaf {
                                Pat::Wildcard(_, _) => {
                                    has_wild = true;
                                    *env = before.clone();
                                    env.push(HashMap::new());
                                    let tb = self.stmts(body, env, ret, loops)?;
                                    pop_scope_checked(env, l, c)?;
                                    check_outer_linear_unchanged(&before, env, l, c)?;
                                    tarms.push((None, Vec::new(), tb));
                                }
                                Pat::Variant { name, binds } => {
                                    let vname = match name.v.split_once("::") {
                                        Some((en, vn)) => {
                                            if en != ename {
                                                return diag(
                                                    format!("pattern {} is not a variant of {ename}", name.v),
                                                    name.line,
                                                    name.col,
                                                );
                                            }
                                            vn
                                        }
                                        None => name.v.as_str(),
                                    };
                                    let vi = variants
                                        .iter()
                                        .position(|(vn, _)| vn == vname)
                                        .ok_or(())
                                        .map_err(|_| Diag {
                                            msg: format!("enum {ename} has no variant {vname}"),
                                            line: name.line,
                                            col: name.col,
                                        })?;
                                    let ptys = &variants[vi].1;
                                    if binds.len() != ptys.len() {
                                        return diag(
                                            format!(
                                                "{ename}::{vname} has {} payload field(s), pattern binds {}",
                                                ptys.len(),
                                                binds.len()
                                            ),
                                            name.line,
                                            name.col,
                                        );
                                    }
                                    covered.insert(vi);
                                    *env = before.clone();
                                    env.push(HashMap::new());
                                    let mut tbinds = Vec::new();
                                    for (b, pty) in binds.iter().zip(ptys.iter()) {
                                        bind(env, &b.v, pty.clone(), false);
                                        tbinds.push((b.v.clone(), pty.clone()));
                                    }
                                    let tb = self.stmts(body, env, ret, loops)?;
                                    pop_scope_checked(env, l, c)?;
                                    check_outer_linear_unchanged(&before, env, l, c)?;
                                    tarms.push((Some(vi as u32), tbinds, tb));
                                }
                                Pat::Binding(b) => {
                                    return diag(
                                        "whole-enum binding patterns are not supported; use a variant pattern or `_`",
                                        b.line,
                                        b.col,
                                    );
                                }
                                Pat::LitInt(_) | Pat::LitBool(_) | Pat::LitStr(_) => {
                                    return diag(
                                        "literal pattern used on an enum value",
                                        l,
                                        c,
                                    )
                                }
                                Pat::Range { .. } | Pat::Struct { .. } => {
                                    return diag("pattern does not match an enum value", l, c)
                                }
                                Pat::Or(_) => unreachable!(),
                            }
                        }
                    }
                    if !has_wild {
                        for (vi, (vname, _)) in variants.iter().enumerate() {
                            if !covered.contains(&vi) {
                                return diag(
                                    format!("non-exhaustive match on {ename}: missing variant `{ename}::{vname}`"),
                                    l,
                                    c,
                                );
                            }
                        }
                    }
                    check_outer_linear_unchanged(&before, env, l, c)?;
                    *env = before;
                    Ok(HS::Match { expr: te, arms: tarms })
                } else if matches!(te.ty, RTy::I64 | RTy::Bool | RTy::Str | RTy::Struct(_)) {
                    let scrut_ty = te.ty.clone();
                    let temp = format!("__match_lit{}", self.try_seq);
                    self.try_seq += 1;
                    let temp_ht = HT { e: HE::Var(temp.clone()), ty: scrut_ty.clone() };
                    let mut cond_arms: Vec<(HT, Vec<HS>)> = Vec::new();
                    let mut wild: Option<Vec<HS>> = None;
                    let mut bool_true = false;
                    let mut bool_false = false;
                    for (pat, body) in arms {
                        let mut leaves = Vec::new();
                        flatten_pat(pat, &mut leaves);
                        for leaf in leaves {
                            let mut binds: Vec<(String, RTy, HT)> = Vec::new();
                            let cond_opt = self.pattern_cond(&temp_ht, &leaf, &mut binds, l, c)?;
                            *env = before.clone();
                            env.push(HashMap::new());
                            for (bn, bt, _) in &binds {
                                bind(env, bn, bt.clone(), false);
                            }
                            let tb = self.stmts(body, env, ret, loops)?;
                            pop_scope_checked(env, l, c)?;
                            check_outer_linear_unchanged(&before, env, l, c)?;
                            *env = before.clone();
                            let mut arm_stmts: Vec<HS> = binds
                                .into_iter()
                                .map(|(bn, _, h)| HS::Let {
                                    name: bn,
                                    mutable: false,
                                    expr: h,
                                })
                                .collect();
                            arm_stmts.extend(tb);
                            if let Pat::LitBool(b) = &leaf {
                                if *b { bool_true = true; } else { bool_false = true; }
                            }
                            match cond_opt {
                                None => {
                                    if wild.is_some() {
                                        return diag("duplicate wildcard match arm", l, c);
                                    }
                                    if !cond_arms.is_empty() {
                                        // wildcard must be last; records arms already seen
                                    }
                                    wild = Some(arm_stmts);
                                }
                                Some(cond) => {
                                    if wild.is_some() {
                                        return diag("wildcard match arm must be last", l, c);
                                    }
                                    cond_arms.push((cond, arm_stmts));
                                }
                            }
                        }
                    }
                    if wild.is_none() {
                        if matches!(scrut_ty, RTy::Bool) && bool_true && bool_false {
                            // exhaustive without a wildcard
                        } else if matches!(scrut_ty, RTy::Bool) {
                            return diag("non-exhaustive match on bool: add true/false or `_`", l, c);
                        } else {
                            return diag("non-exhaustive match: add a wildcard `_` arm", l, c);
                        }
                    }
                    let mut chain: Vec<HS> = match wild {
                        Some(w) => w,
                        None => vec![HS::Return(None)],
                    };
                    for (cond, arm) in cond_arms.into_iter().rev() {
                        chain = vec![HS::If { cond, then: arm, els: chain }];
                    }
                    let mut then = vec![HS::Let { name: temp, mutable: false, expr: te }];
                    then.extend(chain);
                    check_outer_linear_unchanged(&before, env, l, c)?;
                    *env = before;
                    Ok(HS::If {
                        cond: HT { e: HE::Bool(true), ty: RTy::Bool },
                        then,
                        els: Vec::new(),
                    })
                } else {
                    diag(
                        format!("match requires an enum, scalar, or struct value, found {}", self.show(&te.ty)),
                        expr.line,
                        expr.col,
                    )
                }
            }
            Stmt::While { cond, body } => {
                let tc = self.expr(cond, env, loops)?;
                if tc.ty != RTy::Bool {
                    return diag(
                        format!("while needs bool, found {}", self.show(&tc.ty)),
                        cond.line,
                        cond.col,
                    );
                }
                let before = env.clone();
                env.push(HashMap::new());
                let b = self.stmts(body, env, ret, loops + 1)?;
                pop_scope_checked(env, l, c)?;
                check_outer_linear_unchanged(&before, env, l, c)?;
                *env = before;
                Ok(HS::While { cond: tc, body: b })
            }
            Stmt::For { var, lo, hi, body } => {
                let tlo = self.expr(lo, env, loops)?;
                let thi = self.expr(hi, env, loops)?;
                if tlo.ty != RTy::I64 || thi.ty != RTy::I64 {
                    return diag("for ranges need i64 bounds", l, c);
                }
                let before = env.clone();
                env.push(HashMap::new());
                bind(env, &var.v, RTy::I64, false);
                let b = self.stmts(body, env, ret, loops + 1)?;
                pop_scope_checked(env, l, c)?;
                check_outer_linear_unchanged(&before, env, l, c)?;
                *env = before;
                Ok(HS::For {
                    var: var.v.clone(),
                    lo: tlo,
                    hi: thi,
                    body: b,
                })
            }
            Stmt::Break => {
                if loops == 0 {
                    return diag("break outside a loop", l, c);
                }
                Ok(HS::Break)
            }
            Stmt::Continue => {
                if loops == 0 {
                    return diag("continue outside a loop", l, c);
                }
                Ok(HS::Continue)
            }
            Stmt::Return(e) => {
                let te = match e {
                    Some(e) => Some(self.expr_expected(e, env, loops, Some(ret))?),
                    None => None,
                };
                match (ret, &te) {
                    (RTy::Unit, None) => {}
                    (RTy::Unit, Some(_)) => return diag("returning a value from a unit fn", l, c),
                    (w, Some(t)) if *w == t.ty => {}
                    (w, Some(t)) => {
                        return diag(
                            format!("return wants {}, found {}", self.show(w), self.show(&t.ty)),
                            l,
                            c,
                        )
                    }
                    (_, None) => return diag("bare return in a fn that returns a value", l, c),
                }
                Ok(HS::Return(te))
            }
            Stmt::Expr(e) => {
                let te = self.expr(e, env, loops)?;
                if is_linear(&te.ty) {
                    return diag(
                        "linear value must be moved, returned, or stored — not dropped",
                        e.line,
                        e.col,
                    );
                }
                Ok(HS::Expr(te))
            }
            // `uncall f(args);` — statement position: dispatch the
            // inverse program and discard the result (Janus `uncall`).
            Stmt::Uncall { name, args } => {
                let e = sp(Expr::Uncall(name.v.clone(), args.clone()), l, c);
                Ok(HS::Expr(self.expr(&e, env, loops)?))
            }
            // `if test { S } else { T } fi assertion` — Janus dual-branch.
            // Forward semantics: run the branch `test` selects, then the
            // assertion must hold on exit — it is appended to both
            // branches as `if assertion {} else { die() }`. The assertion
            // is the reversibility contract: its truth value must
            // identify the branch taken so the inverse can route.
            Stmt::RevIf {
                test,
                assertion,
                then,
                els,
            } => {
                if els.is_empty() {
                    return diag(
                        "`fi` needs an `else` branch — reversible conditionals are dual",
                        l,
                        c,
                    );
                }
                let tc = self.expr(test, env, loops)?;
                if tc.ty != RTy::Bool {
                    return diag(
                        format!("`fi` test needs bool, found {}", self.show(&tc.ty)),
                        test.line,
                        test.col,
                    );
                }
                let ac = self.expr(assertion, env, loops)?;
                if ac.ty != RTy::Bool {
                    return diag(
                        format!(
                            "`fi` assertion needs bool, found {}",
                            self.show(&ac.ty)
                        ),
                        assertion.line,
                        assertion.col,
                    );
                }
                let die = self.call("die", &[], env, loops, l, c)?;
                // Janus dual-if: the assertion must hold after the
                // then-branch and NOT hold after the else-branch — it
                // discriminates which branch ran, which is what makes
                // the conditional invertible.
                let check_then = HS::If {
                    cond: ac.clone(),
                    then: Vec::new(),
                    els: vec![HS::Expr(die.clone())],
                };
                let check_els = HS::If {
                    cond: ac,
                    then: vec![HS::Expr(die)],
                    els: Vec::new(),
                };
                let before = env.clone();
                env.push(HashMap::new());
                let mut t = self.stmts(then, env, ret, loops)?;
                pop_scope_checked(env, l, c)?;
                let then_env = env.clone();
                *env = before.clone();
                env.push(HashMap::new());
                let mut e = self.stmts(els, env, ret, loops)?;
                pop_scope_checked(env, l, c)?;
                let else_env = env.clone();
                merge_if_linear(&before, &then_env, &else_env, env, l, c)?;
                t.push(check_then);
                e.push(check_els);
                Ok(HS::If {
                    cond: tc,
                    then: t,
                    els: e,
                })
            }
            // `x <=> y` — exchange two mutable cells. Desugars through a
            // temp: `var t = x; x = y; y = t`. Self-inverse by
            // construction — running it twice restores both operands.
            // HS has no Seq node, so the triple rides an always-true
            // guard — same trick the parser uses for other desugars.
            Stmt::Swap { left, right } => {
                let lname = match &left.v {
                    Expr::Ident(n) => n.clone(),
                    _ => {
                        return diag(
                            "`<=>` operands must be plain mutable names",
                            left.line,
                            left.col,
                        )
                    }
                };
                let rname = match &right.v {
                    Expr::Ident(n) => n.clone(),
                    _ => {
                        return diag(
                            "`<=>` operands must be plain mutable names",
                            right.line,
                            right.col,
                        )
                    }
                };
                for (n, e) in [(&lname, left), (&rname, right)] {
                    match lookup(env, n) {
                        Some(b) if b.mutable && !is_linear(&b.ty) && !b.moved => {}
                        Some(b) if is_linear(&b.ty) => {
                            return diag(
                                format!("linear values are move-only — `<=>` cannot swap `{n}`"),
                                e.line,
                                e.col,
                            )
                        }
                        _ => {
                            return diag(
                                format!("`<=>` needs mutable vars — `{n}` is not one"),
                                e.line,
                                e.col,
                            )
                        }
                    }
                }
                let tmp = format!("__swap_{}_{}", l, c);
                let lty = lookup(env, &lname).map(|b| b.ty.clone()).unwrap();
                let rty = lookup(env, &rname).map(|b| b.ty.clone()).unwrap();
                if lty != rty {
                    return diag(
                        format!(
                            "`<=>` needs same-typed vars — {} vs {}",
                            self.show(&lty),
                            self.show(&rty)
                        ),
                        l,
                        c,
                    );
                }
                let var = |n: &str, ty: RTy| HT {
                    e: HE::Var(n.to_string()),
                    ty,
                };
                let seq = vec![
                    HS::Let {
                        name: tmp.clone(),
                        mutable: true,
                        expr: var(&lname, lty.clone()),
                    },
                    HS::Assign {
                        name: lname.clone(),
                        op: AssignOp::Set,
                        expr: var(&rname, rty.clone()),
                    },
                    HS::Assign {
                        name: rname.clone(),
                        op: AssignOp::Set,
                        expr: var(&tmp, lty),
                    },
                ];
                Ok(HS::If {
                    cond: HT {
                        e: HE::Bool(true),
                        ty: RTy::Bool,
                    },
                    then: seq,
                    els: Vec::new(),
                })
            }
        }
    }
}

/// does every path through this statement list hit a `return` before
/// reaching the end? any top-level `return` exits unconditionally —
/// statements after it are dead code. a trailing bare expression is NOT
/// a return (host fns return explicitly; expression statements discard).
fn definitely_returns(stmts: &[HS]) -> bool {
    if stmts.iter().any(|s| matches!(s, HS::Return(_))) {
        return true;
    }
    match stmts.last() {
        Some(HS::If { cond, then, els }) => {
            if matches!(&cond.e, HE::Bool(true)) && els.is_empty() {
                definitely_returns(then)
            } else {
                !els.is_empty() && definitely_returns(then) && definitely_returns(els)
            }
        }
        Some(HS::Match { arms, .. }) => {
            !arms.is_empty() && arms.iter().all(|(_, _, b)| definitely_returns(b))
        }
        _ => false,
    }
}

/// check the host stratum against the ane programs it can call.
///
/// Generic instantiation is recursive and can build deeply nested concrete
/// types (and clone templates); run it on a dedicated stack so deep, finite
/// polymorphic instantiations do not exhaust the caller's default stack.
pub(crate) fn check(
    p: &Program,
    hostfns: &[Sp<HFn>],
    externs: &[Sp<ExternFn>],
    structs: &[(String, Vec<(String, HTy)>)],
    enums: &[(String, Vec<(String, Vec<HTy>)>)],
    declared_caps: &[String],
    ck: &Ck,
    ane: &[(String, TProgram)],
    tables: &[(String, Ty, Option<String>)],
) -> CResult<HProgram> {
    std::thread::scope(|scope| {
        let handle = std::thread::Builder::new()
            .name("hostck".into())
            .stack_size(128 * 1024 * 1024)
            .spawn_scoped(scope, || {
                check_inner(
                    p,
                    hostfns,
                    externs,
                    structs,
                    enums,
                    declared_caps,
                    ck,
                    ane,
                    tables,
                )
            })
            .map_err(|e| Diag {
                msg: format!("cannot start host typechecker: {e}"),
                line: 0,
                col: 0,
            })?;
        match handle.join() {
            Ok(r) => r,
            Err(_) => diag("host typechecker panicked", 0, 0),
        }
    })
}

fn check_inner(
    p: &Program,
    hostfns: &[Sp<HFn>],
    externs: &[Sp<ExternFn>],
    structs: &[(String, Vec<(String, HTy)>)],
    enums: &[(String, Vec<(String, Vec<HTy>)>)],
    declared_caps: &[String],
    ck: &Ck,
    ane: &[(String, TProgram)],
    tables: &[(String, Ty, Option<String>)],
) -> CResult<HProgram> {
    // Separate closure templates and generic host fns from ordinary host
    // fns. Closure/generic bodies are typechecked on demand at their use
    // sites and appended to HProgram.fns as synthetic instances.
    let mut normals: Vec<Sp<HFn>> = Vec::new();
    let mut closure_templates: HashMap<String, Sp<HFn>> = HashMap::new();
    let mut generic_decls: HashMap<String, (Sp<HFn>, Vec<String>)> = HashMap::new();
    // Generic host functions carry explicit type parameters in the AST
    // (`Decl::GenericHostFn`); they are registered here, not disguised as
    // synthetic capabilities. `typeck` leaves these declarations alone
    // (its collect pass only needs ordinary host fns), so scan the program.
    for d in &p.decls {
        if let Decl::GenericHostFn { func, typarams } = d {
            if func.v.name == "main" {
                return diag("`main` cannot be generic", func.line, func.col);
            }
            let tps: Vec<String> = typarams.iter().map(|t| t.v.clone()).collect();
            generic_decls.insert(func.v.name.clone(), (func.clone(), tps));
        }
    }
    for f in hostfns {
        if f.v.name.starts_with("__closure_") {
            closure_templates.insert(f.v.name.clone(), f.clone());
            continue;
        }
        if generic_decls.contains_key(&f.v.name) {
            continue;
        }
        normals.push(f.clone());
    }
    let nfns = normals.len();
    let mut hk = Hk {
        fns: HashMap::new(),
        fndecl: normals.iter().map(|f| f.v.clone()).collect(),
        fnlocs: normals.iter().map(|f| (f.line, f.col)).collect(),
        externs: Vec::new(),
        ext_map: HashMap::new(),
        structs: Vec::new(),
        enums: Vec::new(),
        progs: HashMap::new(),
        globals: HashMap::new(),
        sealed: HashSet::new(),
        glist: Vec::new(),
        states: HashMap::new(),
        rev_invs: HashMap::new(),
        cur_fn: 0,
        callees: vec![HashSet::new(); nfns],
        direct_caps: vec![Vec::new(); nfns],
        direct_stoch: vec![None; nfns],
        direct_steering: vec![None; nfns],
        try_seq: 0,
        gmap: HashMap::new(),
        closure_templates,
        generic_decls,
        base_nfns: nfns,
        extra_fns: Vec::new(),
        generic_depth: 0,
        generic_cache: HashMap::new(),
        generic_effects: HashMap::new(),
    };
    // `uncall` resolution — every `rev fn` maps to its inverse program:
    // the `inv` clause's declared name, else the derived `{name}_inv`.
    for d in &p.decls {
        match d {
            Decl::Fn(f) if f.v.target == Target::Rev => {
                let inv = f
                    .v
                    .inv
                    .as_ref()
                    .map(|i| i.v.clone())
                    .unwrap_or_else(|| format!("{}_inv", f.v.name));
                hk.rev_invs.insert(f.v.name.clone(), inv);
            }
            Decl::HostFn(f) if f.v.rev => {
                hk.rev_invs
                    .insert(f.v.name.clone(), format!("{}_inv", f.v.name));
            }
            _ => {}
        }
    }
    // Built-in sovereign organ enums: `Reflex` (axon) and `Decision` (akicita),
    // unless overridden by an explicit declaration in source.
    if !enums.iter().any(|(n, _)| n == "Reflex") {
        hk.enums.push((
            "Reflex".into(),
            vec![
                ("Pass".into(), vec![]),
                ("Alert".into(), vec![RTy::Str]),
                ("Brake".into(), vec![RTy::Str]),
                ("Quarantine".into(), vec![RTy::Str]),
            ],
        ));
    }
    if !enums.iter().any(|(n, _)| n == "Decision") {
        hk.enums.push((
            "Decision".into(),
            vec![
                ("Permit".into(), vec![]),
                ("Hold".into(), vec![RTy::Str]),
                ("Deny".into(), vec![RTy::Str]),
            ],
        ));
    }
    // Built-in sovereign organ structs: `Vote` and `QuorumVerdict` (tokala).
    if !structs.iter().any(|(n, _)| n == "Vote") {
        hk.structs.push((
            "Vote".into(),
            vec![
                ("seat".into(), RTy::Str),
                ("approve".into(), RTy::Bool),
                ("reason".into(), RTy::Str),
            ],
        ));
    }
    if !structs.iter().any(|(n, _)| n == "QuorumVerdict") {
        hk.structs.push((
            "QuorumVerdict".into(),
            vec![
                ("approved".into(), RTy::Bool),
                ("yes".into(), RTy::I64),
                ("no".into(), RTy::I64),
                ("dissent".into(), RTy::Vec(Box::new(RTy::Str))),
                ("hash".into(), RTy::Str),
            ],
        ));
    }
    // Pre-register user enum names with empty variants so structs/enums can
    // reference each other, then resolve payload types.
    let enum_base = hk.enums.len();
    for (name, _) in enums {
        if hk.enums.iter().any(|(n, _)| n == name) || hk.structs.iter().any(|(n, _)| n == name) {
            return diag(format!("duplicate type {name}"), 0, 0);
        }
        hk.enums.push((name.clone(), Vec::new()));
    }
    // struct table — fields resolved now so recursive references fail
    for (name, fields) in structs {
        let mut rfields = Vec::new();
        for (fname, fty) in fields {
            rfields.push((fname.clone(), hk.resolve(fty, 0, 0)?));
        }
        if hk.structs.iter().any(|(n, _)| n == name) {
            return diag(format!("duplicate struct {name}"), 0, 0);
        }
        hk.structs.push((name.clone(), rfields));
    }
    for (idx, (_, variants)) in enums.iter().enumerate() {
        let mut rvars = Vec::new();
        for (vname, ptys) in variants {
            let mut rptys = Vec::new();
            for pty in ptys {
                rptys.push(hk.resolve(pty, 0, 0)?);
            }
            rvars.push((vname.clone(), rptys));
        }
        hk.enums[enum_base + idx].1 = rvars;
    }
    // extern fn table — resolved after structs/enums so extern signatures
    // can reference any type.
    for ef in externs {
        if hk.ext_map.contains_key(&ef.v.name) {
            return diag(
                format!("duplicate extern fn {}", ef.v.name),
                ef.line,
                ef.col,
            );
        }
        let mut rargs = Vec::new();
        for (_, aty) in &ef.v.args {
            rargs.push(hk.resolve(&aty.v, aty.line, aty.col)?);
        }
        let rret = match &ef.v.ret {
            Some(rt) => hk.resolve(&rt.v, rt.line, rt.col)?,
            None => RTy::Unit,
        };
        let caps: Vec<String> = ef.v.caps.iter().map(|c| norm_cap(&c.v)).collect();
        let idx = hk.externs.len() as u32;
        hk.ext_map.insert(ef.v.name.clone(), idx);
        hk.externs.push(HExtern {
            name: ef.v.name.clone(),
            args: rargs,
            ret: rret,
            det: ef.v.det != DetMode::Stoch,
            caps,
        });
    }
    // ane program values — first-class, callable
    for (i, (name, prog)) in ane.iter().enumerate() {
        let pargs: Vec<RTy> = prog
            .ios
            .iter()
            .filter(|(_, d, _)| *d == IoDir::In)
            .map(|(_, _, t)| RTy::Tensor(t.clone()))
            .collect();
        let pret = prog
            .ios
            .iter()
            .find(|(_, d, _)| *d == IoDir::Out)
            .map(|(_, _, t)| RTy::Tensor(t.clone()))
            .unwrap_or(RTy::Unit);
        let ty = RTy::AneFn(pargs.clone(), Box::new(pret.clone()));
        hk.progs.insert(name.clone(), (i as u32, pargs, pret));
        let gi = hk.glist.len() as u32;
        hk.glist
            .push((name.clone(), GVal::Prog { idx: i as u32 }, ty.clone()));
        hk.globals.insert(name.clone(), (gi, ty));
    }
    // params: host-visible unless sealed — the constitutional boundary.
    let mut pnames: Vec<_> = ck.params.keys().cloned().collect();
    pnames.sort();
    for pname in pnames {
        let (qual, ty, src) = ck.params.get(&pname).unwrap().clone();
        let ct = resolve_ty_pub(&ty)?;
        if qual == Qual::Sealed {
            // sealed params are physically unnameable in host code —
            // they never enter the global table.
            hk.sealed.insert(pname);
            continue;
        }
        let rty = RTy::Tensor(ct.clone());
        let gi = hk.glist.len() as u32;
        hk.glist.push((
            pname.clone(),
            GVal::Param {
                name: pname.clone(),
                ty: ct,
                src,
            },
            rty.clone(),
        ));
        hk.globals.insert(pname, (gi, rty));
    }
    // tables — host data sources, indexable like params.
    for (tname, tty, tsrc) in tables {
        let ct = resolve_ty_pub(tty)?;
        if hk.globals.contains_key(tname) {
            return diag(format!("{tname} declared twice"), 0, 0);
        }
        let rty = RTy::Tensor(ct.clone());
        let gi = hk.glist.len() as u32;
        hk.glist.push((
            tname.clone(),
            GVal::Table {
                name: tname.clone(),
                ty: ct,
                src: tsrc.clone(),
            },
            rty.clone(),
        ));
        hk.globals.insert(tname.clone(), (gi, rty));
    }
    // state fields — the on-chip mirror, readable by the organism.
    let mut used_by: HashMap<String, Vec<String>> = HashMap::new(); // key → programs
    for (pname, tp) in ane {
        for (key, port, ty) in &tp.states {
            used_by.entry(key.clone()).or_default().push(pname.clone());
            let gkey = format!("{pname}.{key}");
            let rty = RTy::Tensor(ty.clone());
            let gi = hk.glist.len() as u32;
            hk.glist.push((
                gkey.clone(),
                GVal::State {
                    key: gkey.clone(),
                    port: port.clone(),
                    ty: ty.clone(),
                },
                rty.clone(),
            ));
            hk.globals.insert(gkey, (gi, rty));
        }
    }
    for (pname, tp) in ane {
        for (key, _, ty) in &tp.states {
            let (sname, fname) = match key.split_once('.') {
                Some(p) => p,
                None => continue,
            };
            // qualified: `layer0.kv.k0lo`
            hk.states
                .entry(format!("{pname}.{sname}"))
                .or_default()
                .insert(fname.to_string(), hk.globals[&format!("{pname}.{key}")].0);
            // unqualified `kv.k0lo` — only when unambiguous
            if used_by.get(key).map(|v| v.len()) == Some(1) {
                let gkey = key.to_string();
                if !hk.globals.contains_key(&gkey) {
                    let rty = RTy::Tensor(ty.clone());
                    let gi = hk.glist.len() as u32;
                    let port = format!("{sname}_{fname}");
                    hk.glist.push((
                        gkey.clone(),
                        GVal::State {
                            key: format!("{pname}.{key}"),
                            port,
                            ty: ty.clone(),
                        },
                        rty.clone(),
                    ));
                    hk.globals.insert(gkey, (gi, rty));
                }
                hk.states
                    .entry(sname.to_string())
                    .or_default()
                    .insert(fname.to_string(), hk.globals[key].0);
            }
        }
    }
    // fn name → index
    for (i, f) in hk.fndecl.iter().enumerate() {
        if hk.fns.insert(f.name.clone(), i as u32).is_some() {
            return diag(format!("duplicate host fn {}", f.name), 0, 0);
        }
        if hk.progs.contains_key(&f.name) {
            return diag(
                format!("{} is both an ane program and a host fn", f.name),
                0,
                0,
            );
        }
    }
    let reflex_ei = hk
        .enums
        .iter()
        .position(|(n, _)| n == "Reflex")
        .unwrap_or(0) as u32;
    // check each fn body
    let mut fns = Vec::new();
    for (i, f) in hk.fndecl.clone().iter().enumerate() {
        hk.cur_fn = i;
        let mut env: HEnv = vec![HashMap::new()];
        let mut args = Vec::new();
        for (an, aty) in &f.args {
            let rt = hk.resolve(&aty.v, aty.line, aty.col)?;
            env[0].insert(
                an.v.clone(),
                HBind {
                    ty: rt.clone(),
                    mutable: false,
                    moved: false,
                },
            );
            args.push((an.v.clone(), rt));
        }
        let ret = match &f.ret {
            Some(rt) => hk.resolve(&rt.v, rt.line, rt.col)?,
            None => RTy::Unit,
        };
        let decl = normals[i].clone();
        if f.is_reflex && ret != RTy::Enum(reflex_ei) {
            return diag(
                format!(
                    "reflex `{}` must return `Reflex`, found {}",
                    f.name,
                    hk.show(&ret)
                ),
                decl.line,
                decl.col,
            );
        }
        // If a host fn has an explicit `cap a, b` signature, those caps
        // are also required by anyone calling it.
        if let Some(cs) = &f.caps {
            for c in cs {
                hk.direct_caps[i].push((norm_cap(&c.v), c.line, c.col));
            }
        }
        let body = hk.stmts(&decl.v.body, &mut env, &ret, 0)?;
        check_linear_consumed(&env, decl.line, decl.col)?;
        if ret != RTy::Unit && !definitely_returns(&body) {
            return diag(
                format!(
                    "{} may reach its end without returning {}",
                    f.name,
                    hk.show(&ret)
                ),
                decl.line,
                decl.col,
            );
        }
        fns.push(HFnT {
            name: f.name.clone(),
            args,
            ret,
            is_reflex: f.is_reflex,
            det: true,
            caps: Vec::new(),
            body,
        });
    }

    // ---- Constitutional Pass: Determinism (`det`/`stoch`), Reflex Bounds,
    //      and Transitive Capability Soundness (`cap`) ----
    let mut is_stoch: Vec<Option<(String, usize, usize)>> = (0..nfns)
        .map(|i| {
            if let Some(s) = &hk.direct_stoch[i] {
                Some(s.clone())
            } else if hk.fndecl[i].det == DetMode::Stoch {
                Some((hk.fndecl[i].name.clone(), hk.fnlocs[i].0, hk.fnlocs[i].1))
            } else {
                None
            }
        })
        .collect();
    let mut steers: Vec<Option<(String, usize, usize)>> = hk.direct_steering.clone();
    let mut fn_caps: Vec<HashMap<String, (usize, usize)>> = (0..nfns)
        .map(|i| {
            let mut m = HashMap::new();
            for (c, l, col) in &hk.direct_caps[i] {
                m.entry(c.clone()).or_insert((*l, *col));
            }
            m
        })
        .collect();

    loop {
        let mut changed = false;
        for i in 0..nfns {
            for &(callee, cl, cc) in &hk.callees[i] {
                if is_stoch[i].is_none() {
                    if let Some((why, _, _)) = &is_stoch[callee] {
                        is_stoch[i] =
                            Some((format!("{} -> {why}", hk.fndecl[callee].name), cl, cc));
                        changed = true;
                    }
                }
                if steers[i].is_none() {
                    if let Some((why, _, _)) = &steers[callee] {
                        steers[i] = Some((format!("{} -> {why}", hk.fndecl[callee].name), cl, cc));
                        changed = true;
                    }
                }
                let callee_caps: Vec<(String, (usize, usize))> = fn_caps[callee]
                    .iter()
                    .map(|(k, v)| (k.clone(), *v))
                    .collect();
                for (cap_name, _) in callee_caps {
                    if !fn_caps[i].contains_key(&cap_name) {
                        fn_caps[i].insert(cap_name, (cl, cc));
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // ---- Determinism flow: `det` param qualifiers --------------------
    // A `det`-marked param refuses stoch-provenance values — sampled
    // output cannot reach deterministic sinks without crossing `verify`.
    {
        use crate::ast::{Expr, Stmt};
        let name_idx: HashMap<&str, usize> = hk
            .fndecl
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.as_str(), i))
            .collect();
        let det_params: Vec<Vec<usize>> = hk
            .fndecl
            .iter()
            .map(|f| {
                f.args
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, t))| matches!(t.v, crate::ast::HTy::Det(_)))
                    .map(|(i, _)| i)
                    .collect()
            })
            .collect();
        // prov(e, vars): does this expression's value derive from stoch?
        fn prov(
            e: &Expr,
            vars: &HashMap<String, bool>,
            name_idx: &HashMap<&str, usize>,
            is_stoch: &[Option<(String, usize, usize)>],
            det_params: &[Vec<usize>],
            fnames: &[String],
        ) -> CResult<bool> {
            Ok(match e {
                Expr::Lit(_) | Expr::Int(_) | Expr::Bool(_) | Expr::Str(_) => false,
                Expr::Ident(n) => vars.get(n.as_str()).copied().unwrap_or(false),
                Expr::VecLit(es) => es
                    .iter()
                    .map(|x| prov(&x.v, vars, name_idx, is_stoch, det_params, fnames))
                    .collect::<Result<Vec<_>, _>>()?
                    .into_iter()
                    .any(|b| b),
                Expr::MapLit(kvs) => {
                    let mut s = false;
                    for (k, v) in kvs {
                        s = s
                            || prov(&k.v, vars, name_idx, is_stoch, det_params, fnames)?
                            || prov(&v.v, vars, name_idx, is_stoch, det_params, fnames)?;
                    }
                    s
                }
                Expr::StructLit(_, fs) => fs
                    .iter()
                    .map(|(_, x)| prov(&x.v, vars, name_idx, is_stoch, det_params, fnames))
                    .collect::<Result<Vec<_>, _>>()?
                    .into_iter()
                    .any(|b| b),
                Expr::Unary(_, x) | Expr::Transpose(x) | Expr::Try(x) => {
                    prov(&x.v, vars, name_idx, is_stoch, det_params, fnames)?
                }
                Expr::Bin(_, a, b) => {
                    prov(&a.v, vars, name_idx, is_stoch, det_params, fnames)?
                        || prov(&b.v, vars, name_idx, is_stoch, det_params, fnames)?
                }
                Expr::Index(b, idxs) => {
                    let mut s = prov(&b.v, vars, name_idx, is_stoch, det_params, fnames)?;
                    for i in idxs {
                        match &i.v {
                            crate::ast::Index::Expr(ie) => {
                                s = s || prov(&ie.v, vars, name_idx, is_stoch, det_params, fnames)?
                            }
                            crate::ast::Index::Range(lo, hi) => {
                                if let Some(x) = lo {
                                    s = s
                                        || prov(
                                            &x.v, vars, name_idx, is_stoch, det_params, fnames,
                                        )?;
                                }
                                if let Some(x) = hi {
                                    s = s
                                        || prov(
                                            &x.v, vars, name_idx, is_stoch, det_params, fnames,
                                        )?;
                                }
                            }
                        }
                    }
                    s
                }
                Expr::Field(b, _) => prov(&b.v, vars, name_idx, is_stoch, det_params, fnames)?,
                Expr::Uncall(_, args) => args
                    .iter()
                    .map(|a| prov(&a.v, vars, name_idx, is_stoch, det_params, fnames))
                    .collect::<Result<Vec<_>, _>>()?
                    .into_iter()
                    .any(|b| b),
                Expr::Call(n, args, named) => {
                    if n == "verify" {
                        // attestation: the programmer asserts the value was
                        // verified — the one sanctioned det bridge.
                        false
                    } else {
                        let mut s = name_idx
                            .get(n.as_str())
                            .map(|&ci| is_stoch[ci].is_some())
                            .unwrap_or(false);
                        for (j, a) in args.iter().enumerate() {
                            let ap = prov(&a.v, vars, name_idx, is_stoch, det_params, fnames)?;
                            s = s || ap;
                            if ap {
                                if let Some(&ci) = name_idx.get(n.as_str()) {
                                    if det_params[ci].contains(&j) {
                                        return diag(
                                            format!(
                                                "stoch value into `det` param of `{}` — route it through verify() or a det source",
                                                fnames[ci]
                                            ),
                                            a.line,
                                            a.col,
                                        );
                                    }
                                }
                            }
                        }
                        for (_, a) in named {
                            s = s || prov(&a.v, vars, name_idx, is_stoch, det_params, fnames)?;
                        }
                        s
                    }
                }
            })
        }
        fn walk(
            stmts: &[crate::ast::Sp<Stmt>],
            vars: &mut HashMap<String, bool>,
            name_idx: &HashMap<&str, usize>,
            is_stoch: &[Option<(String, usize, usize)>],
            det_params: &[Vec<usize>],
            fnames: &[String],
        ) -> CResult<()> {
            for st in stmts {
                let check = |e: &Expr, vars: &HashMap<String, bool>| -> CResult<()> {
                    prov(e, vars, name_idx, is_stoch, det_params, fnames).map(|_| ())
                };
                match &st.v {
                    Stmt::Let { name, expr, .. } => {
                        check(&expr.v, vars)?;
                        let p = prov(&expr.v, vars, name_idx, is_stoch, det_params, fnames)?;
                        vars.insert(name.v.clone(), p);
                    }
                    Stmt::Assign { name, expr, .. } => {
                        let p = prov(&expr.v, vars, name_idx, is_stoch, det_params, fnames)?;
                        vars.insert(name.v.clone(), p);
                    }
                    Stmt::Store { target, expr, .. } => {
                        check(&target.v, vars)?;
                        check(&expr.v, vars)?;
                    }
                    Stmt::If { cond, then, els } => {
                        check(&cond.v, vars)?;
                        walk(then, vars, name_idx, is_stoch, det_params, fnames)?;
                        walk(els, vars, name_idx, is_stoch, det_params, fnames)?;
                    }
                    Stmt::Match { expr, arms } => {
                        check(&expr.v, vars)?;
                        for (_, body) in arms {
                            walk(body, vars, name_idx, is_stoch, det_params, fnames)?;
                        }
                    }
                    Stmt::While { cond, body } => {
                        check(&cond.v, vars)?;
                        walk(body, vars, name_idx, is_stoch, det_params, fnames)?;
                    }
                    Stmt::For { var, lo, hi, body } => {
                        check(&lo.v, vars)?;
                        check(&hi.v, vars)?;
                        vars.insert(var.v.clone(), false);
                        walk(body, vars, name_idx, is_stoch, det_params, fnames)?;
                    }
                    Stmt::Return(Some(e)) | Stmt::Expr(e) => {
                        check(&e.v, vars)?;
                    }
                    _ => {}
                }
            }
            Ok(())
        }
        let fnames: Vec<String> = hk.fndecl.iter().map(|f| f.name.clone()).collect();
        for f in &hk.fndecl {
            let mut vars: HashMap<String, bool> = HashMap::new();
            for (an, _) in &f.args {
                vars.insert(an.v.clone(), false);
            }
            walk(
                &f.body,
                &mut vars,
                &name_idx,
                &is_stoch,
                &det_params,
                &fnames,
            )?;
        }
    }

    let top_caps: HashSet<String> = declared_caps.iter().map(|c| norm_cap(c)).collect();
    for i in 0..nfns {
        let f = &hk.fndecl[i];
        // 1. Reflex non-steering invariant (`axon`: reflexes brake, never steer)
        if f.is_reflex {
            if let Some((why, l, c)) = &steers[i] {
                return diag(
                    format!(
                        "constitutional violation: reflex `{}` cannot steer or halt ({why}) — reflexes brake, never steer",
                        f.name
                    ),
                    *l,
                    *c,
                );
            }
        }
        // 2. Determinism soundness (`det` functions admit no `stoch` interior)
        if f.det == DetMode::Det {
            if let Some((why, l, c)) = &is_stoch[i] {
                let kind = if f.is_reflex {
                    "reflex"
                } else {
                    "deterministic fn"
                };
                return diag(
                    format!(
                        "constitutional violation: {kind} `{}` calls stochastic `{why}` — declare `host stoch fn` or remove nondeterminism",
                        f.name
                    ),
                    *l,
                    *c,
                );
            }
        }
        // 3. Per-function explicit `cap` bound (and reflex zero-cap invariant)
        if let Some(explicit) = &f.caps {
            let allowed: HashSet<String> = explicit.iter().map(|c| norm_cap(&c.v)).collect();
            let mut sorted_used: Vec<_> = fn_caps[i].iter().collect();
            sorted_used.sort_by(|a, b| a.0.cmp(b.0));
            for (cap_name, &(l, c)) in sorted_used {
                if !allowed.contains(cap_name) {
                    if f.is_reflex {
                        return diag(
                            format!(
                                "constitutional violation: reflex `{}` uses capability `{cap_name}` — reflexes cannot hold capabilities",
                                f.name
                            ),
                            l,
                            c,
                        );
                    }
                    return diag(
                        format!(
                            "constitutional violation: fn `{}` uses capability `{cap_name}` not in its declared `cap` set",
                            f.name
                        ),
                        l,
                        c,
                    );
                }
            }
        }
        // 4. Program-wide capability soundness (`no cap::X -> no X`)
        let mut sorted_used: Vec<_> = fn_caps[i].iter().collect();
        sorted_used.sort_by(|a, b| a.0.cmp(b.0));
        for (cap_name, &(l, c)) in &sorted_used {
            if !top_caps.contains(*cap_name) {
                return diag(
                    format!(
                        "constitutional violation: fn `{}` requires capability `{cap_name}` — declare `cap {cap_name}` in the program header",
                        f.name
                    ),
                    l,
                    c,
                );
            }
        }
        fns[i].det = is_stoch[i].is_none();
        fns[i].caps = sorted_used.into_iter().map(|(k, _)| k.clone()).collect();
    }

    let entry = hk.fns.get("main").copied().map(|i| i as usize);
    let mut treaties = HashMap::new();
    for d in &p.decls {
        if let Decl::Treaty { name, allow, deny } = d {
            treaties.insert(
                name.v.clone(),
                (
                    allow.iter().map(|a| a.v.clone()).collect(),
                    deny.iter().map(|a| a.v.clone()).collect(),
                ),
            );
        }
    }
    let mut all_fns = fns;
    all_fns.extend(hk.extra_fns.clone());
    Ok(HProgram {
        fns: all_fns,
        externs: hk.externs,
        structs: hk.structs,
        enums: hk.enums,
        globals: hk.glist,
        entry,
        treaties,
    })
}

/// literal-dims resolution for param/state types in host context.
fn resolve_ty_pub(ty: &Ty) -> CResult<CTy> {
    let mut dims = Vec::new();
    for d in &ty.dims {
        match d {
            Dim::Lit(n) => dims.push(*n),
            Dim::Name(s) => return diag(format!("unbound dim {s} in host-visible type"), 0, 0),
        }
    }
    if let Some(v) = &ty.dt_var {
        return diag(
            format!("dtype param {v} only valid inside generic fns"),
            0,
            0,
        );
    }
    Ok(CTy { dt: ty.dt, dims })
}

#[cfg(test)]
mod try_propagate_tests {
    use crate::parser;
    use crate::typeck;
    use crate::vm::Vm;

    fn vm_of(src: &str) -> Vm {
        let ast = parser::parse(src).expect("parse");
        let checked = typeck::check_all(&ast).expect("check");
        let host = checked.host.expect("host stratum");
        Vm::new(&host, Vec::new(), &crate::lower::sha256_hex(src.as_bytes())).expect("vm")
    }

    #[test]
    fn question_mark_works_in_assignment_and_nested_expressions() {
        let src = r#"
enum Res { Ok(i64), Err(str) }
host fn add(a: i64, b: i64) -> i64 { return a + b; }
host fn get() -> Res { return Res::Ok(7); }
host fn bad() -> Res { return Res::Err("bad"); }
host fn good() -> Res {
    var x = 0;
    x = add(get()?, 5);
    let y = add(x, get()?);
    return Res::Ok(y);
}
host fn fail() -> Res {
    var x = 0;
    x = bad()?;
    return Res::Ok(x);
}
"#;
        let mut vm = vm_of(src);
        let ok = vm.call_fn("good", vec![]).expect("good runs");
        assert!(vm.stringify(&ok).contains("19"), "got {}", vm.stringify(&ok));
        let err = vm.call_fn("fail", vec![]).expect("fail runs");
        assert!(vm.stringify(&err).contains("bad"), "got {}", vm.stringify(&err));
    }
}
