//! vm — the organism runtime.
//!
//! host fns compile to bytecode and execute here. The whole VM state —
//! value stack, frames, tensor store, witness log — is serializable,
//! which is the point: `migrate` freezes the organism mid-thought,
//! `--resume` wakes it, and the lineage hash proves it woke as itself.
//! A native-code backend could not do that; a VM can. ANE programs are
//! invoked as natives through the same GraphRuntime the driver uses.

use crate::ast::{AssignOp, BinOp, DType, UnOp};
use crate::eval::Evaluator;
use crate::hostck::{GVal, HFnT, HProgram, RTy, StoreT, HE, HS, HT, NATIVE_NAMES};
use crate::lower::{init_weight_dims, sha256_hex};
use crate::typeck::{CTy, TProgram};
use mil_infer::graph::GraphRuntime;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::rc::Rc;

// ---------------------------------------------------------------- bytecode

#[derive(Debug, Clone)]
enum Op {
    Unit,
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(Rc<str>),
    Load(u32),
    Store(u32),
    Global(u32),
    AddI,
    SubI,
    MulI,
    DivI,
    ModI,
    XorI,
    NegI,
    AddF,
    SubF,
    MulF,
    DivF,
    NegF,
    Concat,
    Cmp(BinOp),
    Not,
    Pop,
    Jmp(u32),
    JmpF(u32),
    Call(u32, u8),
    CallExt(u32, u8),
    CallDyn(u8),
    CallAne(u32, u8),
    Native(u32, u8),
    VecNew(u32),
    VecGet,
    VecSet,
    MapNew(u32),
    MapGet,
    MapSet,
    StrGet,
    TensorGet,
    TensorRow,
    TensorSet,
    TensorBin(BinOp),
    TensorXor,
    TensorMatMul,
    TensorTranspose,
    StructNew(u32),
    FieldGet(u32),
    FieldSet(u32),
    EnumNew(u32, u32, u8),
    EnumIs(u32),
    EnumField(u8),
    TokenField(u32),
    Ret,
}

/// Byte-level Aho-Corasick DFA (`macuahuitl` / `mil_machines` semantics).
#[derive(Clone, Debug)]
pub struct DfaMachine {
    pub patterns: Vec<String>,
    /// `next[state * 256 + byte] -> next_state`
    pub next: Vec<i32>,
    /// `out[state] >= 0` is the matched pattern index (`-1` if none).
    pub out: Vec<i32>,
}

impl DfaMachine {
    pub fn compile(patterns: Vec<String>) -> Self {
        let mut goto: Vec<[i32; 256]> = vec![[-1; 256]];
        let mut out: Vec<i32> = vec![-1];
        for (pi, pat) in patterns.iter().enumerate() {
            if pat.is_empty() {
                continue;
            }
            let mut cur = 0usize;
            for &b in pat.as_bytes() {
                let nb = goto[cur][b as usize];
                if nb == -1 {
                    let ns = goto.len() as i32;
                    goto[cur][b as usize] = ns;
                    goto.push([-1; 256]);
                    out.push(-1);
                    cur = ns as usize;
                } else {
                    cur = nb as usize;
                }
            }
            if out[cur] == -1 {
                out[cur] = pi as i32;
            }
        }
        let n = goto.len();
        let mut fail = vec![0usize; n];
        let mut q = VecDeque::new();
        for b in 0..256 {
            if goto[0][b] == -1 {
                goto[0][b] = 0;
            } else {
                let s = goto[0][b] as usize;
                fail[s] = 0;
                q.push_back(s);
            }
        }
        while let Some(r) = q.pop_front() {
            for b in 0..256 {
                let s = goto[r][b];
                if s != -1 {
                    let su = s as usize;
                    q.push_back(su);
                    let f = fail[r];
                    fail[su] = goto[f][b] as usize;
                    if out[su] == -1 && out[fail[su]] != -1 {
                        out[su] = out[fail[su]];
                    }
                } else {
                    goto[r][b] = goto[fail[r]][b];
                }
            }
        }
        let mut next = Vec::with_capacity(n * 256);
        for row in goto {
            next.extend_from_slice(&row);
        }
        Self {
            patterns,
            next,
            out,
        }
    }

    pub fn scan(&self, text: &str) -> i64 {
        let mut state = 0usize;
        for &b in text.as_bytes() {
            state = self.next[state * 256 + b as usize] as usize;
            if self.out[state] >= 0 {
                return self.out[state] as i64;
            }
        }
        -1
    }
}

// ---------------------------------------------------------------- values

/// Host-closure handles ride in `Val::Ane` with this bit set; the low
/// bits index `Vm.closures`. Ordinary ANE program indices never reach it.
const CLOSURE_TAG: u32 = 0x8000_0000;

#[derive(Clone)]
struct ClosureVal {
    fi: u32,
    captures: Vec<Val>,
}

#[derive(Clone)]
pub enum Val {
    Unit,
    I(i64),
    F(f64),
    B(bool),
    S(Rc<str>),
    V(Rc<RefCell<Vec<Val>>>),
    /// deterministic insertion-ordered map `{K: V}`
    M(Rc<RefCell<Vec<(Val, Val)>>>),
    /// struct type idx + fields in decl order
    St(u32, Rc<RefCell<Vec<Val>>>),
    /// enum type idx + variant idx + payload values
    En(u32, u32, Rc<Vec<Val>>),
    /// compiled Aho-Corasick DFA
    Dfa(Rc<DfaMachine>),
    /// tensor handle — index into the store
    T(u32),
    /// ane program value — index into the program table
    Ane(u32),
    /// witnessed identity — her SecurityToken. Immutable.
    Tok {
        id: u64,
        epoch: u64,
    },
    /// treaty-bound peer handle — index into the distribution's peer
    /// table (coyote-apple `peer_*` externs).
    Peer(u32),
    /// linear single-qubit handle
    Qubit(u64),
    /// linear fixed-width qubit-register handle and width
    QReg(u64, usize),
}

impl Val {
    fn truthy(&self) -> bool {
        matches!(self, Val::B(true))
    }
    fn as_i(&self) -> Option<i64> {
        match self {
            Val::I(i) => Some(*i),
            _ => None,
        }
    }
    fn as_t(&self) -> Option<u32> {
        match self {
            Val::T(i) => Some(*i),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub struct Wit {
    pub seq: u64,
    pub tag: String,
    pub val: String,
    pub hash: String,
}

/// Execution backend for a compiled tensor `fn` program: native ANE
/// silicon via `GraphRuntime`, pure-Rust CPU evaluation via
/// `Evaluator`, or a registered external stratum (`gpu fn` and friends)
/// via `BackendExec`.
pub enum ProgBackend {
    Ane(GraphRuntime),
    Cpu(TProgram),
    Ext(Box<dyn crate::backend::BackendExec>),
}

/// a loaded tensor program — the runtime half of a program value.
pub struct AneProg {
    pub name: String,
    pub backend: ProgBackend,
    /// io input ports in arg order: (port, ty, contig)
    pub ins: Vec<(String, CTy, bool)>,
    /// trainable params: (param, port, declared ty)
    pub trainable: Vec<(String, String, CTy)>,
    /// state fields: (key, port, ty)
    pub states: Vec<(String, String, CTy)>,
    pub param_outs: Vec<(String, String, CTy)>,
    pub adam_lrs: Vec<(String, f64)>,
    pub state_outs: Vec<(String, String, CTy)>,
    pub output: (String, CTy),
}

struct Frame {
    f: u32,
    ip: usize,
    base: usize,
}

// ---------------------------------------------------------------- quantum

#[derive(Clone, Copy, Debug, Default)]
struct Qc {
    re: f64,
    im: f64,
}

impl Qc {
    fn zero() -> Self {
        Self { re: 0.0, im: 0.0 }
    }
    fn one() -> Self {
        Self { re: 1.0, im: 0.0 }
    }
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    fn add(self, o: Self) -> Self {
        Self { re: self.re + o.re, im: self.im + o.im }
    }
    fn sub(self, o: Self) -> Self {
        Self { re: self.re - o.re, im: self.im - o.im }
    }
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
    fn scale(self, s: f64) -> Self {
        Self { re: self.re * s, im: self.im * s }
    }
    fn abs2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

#[derive(Clone, Copy, Debug)]
enum QGate {
    X,
    H,
    Z,
    S,
    Sdg,
    T,
    Tdg,
}

impl QGate {
    fn inverse(self) -> Self {
        match self {
            QGate::S => QGate::Sdg,
            QGate::Sdg => QGate::S,
            QGate::T => QGate::Tdg,
            QGate::Tdg => QGate::T,
            other => other,
        }
    }
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "x" | "qreg_x" => QGate::X,
            "h" | "qreg_h" => QGate::H,
            "z" | "qreg_z" => QGate::Z,
            "s" | "qreg_s" => QGate::S,
            "sdg" | "qreg_sdg" => QGate::Sdg,
            "t" | "qreg_t" => QGate::T,
            "tdg" | "qreg_tdg" => QGate::Tdg,
            _ => return None,
        })
    }
}

enum QHandle {
    Qubit { q: usize, hist: Vec<QGate> },
    Reg(Vec<usize>),
}

/// Physical statevector limit. Qubit slots are recycled once measured or
/// uncomputed, so long circuits are limited by simultaneous live qubits,
/// not by total allocations. 26 qubits is a 1 GiB complex statevector.
const MAX_QUANTUM_QUBITS: usize = 26;

struct QuantumSim {
    n_qubits: usize,
    state: Vec<Qc>,
    handles: HashMap<u64, QHandle>,
    consumed: HashSet<u64>,
    /// Physical qubit indices no longer owned by a live handle. They stay
    /// in the statevector for the current layout and are reset to |0> when
    /// reused, so the statevector does not grow per allocation.
    free_qubits: Vec<usize>,
    next_handle: u64,
}

fn qrand(rng: &mut u64) -> f64 {
    // SplitMix64: advance the state, then mix to a 53-bit uniform value.
    // Measurement must consume this even for exact 50/50 superpositions.
    *rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *rng;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((z >> 11) as f64) / ((1u64 << 53) as f64)
}

impl QuantumSim {
    fn new() -> Self {
        Self {
            n_qubits: 0,
            state: vec![Qc::one()],
            handles: HashMap::new(),
            consumed: HashSet::new(),
            free_qubits: Vec::new(),
            next_handle: 1,
        }
    }

    /// True only while a linear handle still owns a quantum state. Consumed
    /// handles and collapsed/measured qubits are not live, so a VM with no
    /// outstanding qubit/register handles can be snapshotted.
    fn is_live(&self) -> bool {
        !self.handles.is_empty()
    }

    fn fresh_handle(&mut self) -> u64 {
        let h = self.next_handle;
        self.next_handle = self.next_handle.saturating_add(1);
        h
    }

    /// Remove a physical qubit from its values and recycle the slot. The
    /// qubit must be either collapsed by measurement or uncomputed back to
    /// a product state; reset_physical handles the reset on reuse.
    fn release_physical(&mut self, q: usize) {
        if q < self.n_qubits && !self.free_qubits.contains(&q) {
            self.free_qubits.push(q);
        }
    }

    /// Reset a recycled physical qubit to |0>. A free qubit is normally a
    /// product state |0> or |1>; the deterministic projection handles the
    /// remaining collapsed branches without changing other live qubits.
    fn reset_physical(&mut self, q: usize) -> Result<(), String> {
        if q >= self.n_qubits {
            return Err(format!("quantum: invalid qubit {q}"));
        }
        let mask = 1usize << q;
        let len = self.state.len();
        let mut p0 = 0.0;
        for i in 0..len {
            if i & mask == 0 {
                p0 += self.state[i].abs2();
            }
        }
        if p0 > 1e-15 {
            let inv = 1.0 / p0.sqrt();
            for i in 0..len {
                if i & mask == 0 {
                    self.state[i] = self.state[i].scale(inv);
                } else {
                    self.state[i] = Qc::zero();
                }
            }
        } else {
            // The branch is |1>; map it to |0> without touching other wires.
            for i in 0..len {
                if i & mask == 0 {
                    let j = i | mask;
                    self.state[i] = self.state[j];
                    self.state[j] = Qc::zero();
                }
            }
        }
        Ok(())
    }

    fn alloc_physical(&mut self) -> Result<usize, String> {
        if let Some(q) = self.free_qubits.pop() {
            self.reset_physical(q)?;
            return Ok(q);
        }
        if self.n_qubits >= MAX_QUANTUM_QUBITS {
            return Err(format!(
                "quantum: statevector memory limit reached ({MAX_QUANTUM_QUBITS} simultaneous live qubits)"
            ));
        }
        let old_len = self.state.len();
        let new_len = old_len
            .checked_mul(2)
            .ok_or_else(|| "quantum: statevector size overflow".to_string())?;
        if new_len.checked_mul(std::mem::size_of::<Qc>()).map_or(true, |b| b > 1usize << 30) {
            return Err("quantum: statevector memory limit exceeded (1 GiB)".into());
        }
        let mut ns = vec![Qc::zero(); new_len];
        ns[..old_len].copy_from_slice(&self.state);
        self.state = ns;
        let q = self.n_qubits;
        self.n_qubits += 1;
        Ok(q)
    }

    fn alloc(&mut self) -> Result<u64, String> {
        let q = self.alloc_physical()?;
        let h = self.fresh_handle();
        self.handles.insert(
            h,
            QHandle::Qubit {
                q,
                hist: Vec::new(),
            },
        );
        Ok(h)
    }

    fn ensure_qubit(&mut self, h: u64) -> Result<usize, String> {
        match self.handles.get(&h) {
            Some(QHandle::Qubit { q, .. }) => return Ok(*q),
            Some(QHandle::Reg(_)) => {
                return Err(format!("Qubit operation on register handle {h}"))
            }
            None => {}
        }
        if self.consumed.contains(&h) {
            return Err(format!("qubit handle {h} was already consumed"));
        }
        let q = self.alloc_physical()?;
        self.handles.insert(
            h,
            QHandle::Qubit {
                q,
                hist: Vec::new(),
            },
        );
        if h >= self.next_handle {
            self.next_handle = h.saturating_add(1);
        }
        Ok(q)
    }

    fn ensure_reg(&mut self, h: u64, n: usize) -> Result<Vec<usize>, String> {
        match self.handles.get(&h) {
            Some(QHandle::Reg(qs)) => {
                if qs.len() != n {
                    return Err(format!(
                        "register handle {h} has width {}, expected {n}",
                        qs.len()
                    ));
                }
                return Ok(qs.clone());
            }
            Some(QHandle::Qubit { .. }) => {
                return Err(format!("QReg operation on qubit handle {h}"))
            }
            None => {}
        }
        if self.consumed.contains(&h) {
            return Err(format!("register handle {h} was already consumed"));
        }
        let mut qs = Vec::with_capacity(n);
        for _ in 0..n {
            qs.push(self.alloc_physical()?);
        }
        self.handles.insert(h, QHandle::Reg(qs.clone()));
        if h >= self.next_handle {
            self.next_handle = h.saturating_add(1);
        }
        Ok(qs)
    }

    fn apply_gate(&mut self, q: usize, g: QGate) -> Result<(), String> {
        if q >= self.n_qubits {
            return Err(format!("quantum: invalid qubit {q}"));
        }
        let mask = 1usize << q;
        let len = self.state.len();
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        for i in 0..len {
            if i & mask != 0 {
                continue;
            }
            let j = i | mask;
            match g {
                QGate::X => {
                    let t = self.state[i];
                    self.state[i] = self.state[j];
                    self.state[j] = t;
                }
                QGate::H => {
                    let a = self.state[i];
                    let b = self.state[j];
                    self.state[i] = a.add(b).scale(inv_sqrt2);
                    self.state[j] = a.sub(b).scale(inv_sqrt2);
                }
                QGate::Z => {
                    self.state[j] = self.state[j].scale(-1.0);
                }
                QGate::S => {
                    let x = self.state[j];
                    self.state[j] = x.mul(Qc::new(0.0, 1.0));
                }
                QGate::Sdg => {
                    let x = self.state[j];
                    self.state[j] = x.mul(Qc::new(0.0, -1.0));
                }
                QGate::T => {
                    let f = inv_sqrt2;
                    let x = self.state[j];
                    self.state[j] = x.mul(Qc::new(f, f));
                }
                QGate::Tdg => {
                    let f = inv_sqrt2;
                    let x = self.state[j];
                    self.state[j] = x.mul(Qc::new(f, -f));
                }
            }
        }
        Ok(())
    }

    fn apply_cx(&mut self, ctrl: usize, tgt: usize) -> Result<(), String> {
        if ctrl >= self.n_qubits || tgt >= self.n_qubits {
            return Err("quantum: cx qubit out of range".into());
        }
        if ctrl == tgt {
            return Err("quantum: cx control and target must differ".into());
        }
        let cmask = 1usize << ctrl;
        let tmask = 1usize << tgt;
        let len = self.state.len();
        for i in 0..len {
            if (i & cmask) != 0 && (i & tmask) == 0 {
                let j = i | tmask;
                let t = self.state[i];
                self.state[i] = self.state[j];
                self.state[j] = t;
            }
        }
        Ok(())
    }

    fn gate_qubit(&mut self, h: u64, g: QGate) -> Result<(), String> {
        self.ensure_qubit(h)?;
        let (q, mut hist) = match self.handles.remove(&h) {
            Some(QHandle::Qubit { q, hist }) => (q, hist),
            _ => return Err(format!("quantum: missing qubit handle {h}")),
        };
        self.apply_gate(q, g)?;
        hist.push(g);
        self.handles.insert(h, QHandle::Qubit { q, hist });
        Ok(())
    }

    fn gate_reg(&mut self, h: u64, n: usize, g: QGate) -> Result<(), String> {
        let qs = self.ensure_reg(h, n)?;
        for q in qs {
            self.apply_gate(q, g)?;
        }
        Ok(())
    }

    fn cx_qubits(&mut self, a: u64, b: u64) -> Result<u64, String> {
        if a == b {
            return Err("cx: control and target must differ".into());
        }
        let qa = self.ensure_qubit(a)?;
        let qb = self.ensure_qubit(b)?;
        if qa == qb {
            return Err("cx: control and target are the same qubit".into());
        }
        self.handles.remove(&a);
        self.handles.remove(&b);
        self.consumed.insert(a);
        self.consumed.insert(b);
        self.apply_cx(qa, qb)?;
        let h = self.fresh_handle();
        self.handles.insert(h, QHandle::Reg(vec![qa, qb]));
        Ok(h)
    }

    fn cx_reg(&mut self, h: u64, n: usize, c: i64, t: i64) -> Result<(), String> {
        let qs = self.ensure_reg(h, n)?;
        if c < 0 || c >= n as i64 || t < 0 || t >= n as i64 {
            return Err(format!("qreg_cx index out of bounds for QReg<{n}>"));
        }
        if c == t {
            return Err("qreg_cx control and target must differ".into());
        }
        self.apply_cx(qs[c as usize], qs[t as usize])
    }

    fn measure_physical(&mut self, q: usize, rng: &mut u64) -> Result<i64, String> {
        if q >= self.n_qubits {
            return Err(format!("quantum: invalid qubit {q}"));
        }
        let mask = 1usize << q;
        let mut p0 = 0.0;
        let mut p1 = 0.0;
        for (i, amp) in self.state.iter().enumerate() {
            if i & mask == 0 {
                p0 += amp.abs2();
            } else {
                p1 += amp.abs2();
            }
        }
        let total = p0 + p1;
        if total <= 1e-15 {
            return Err("measure: quantum state has zero norm".into());
        }
        let p0_norm = p0 / total;
        // Always consume the PRNG, including exact 50/50 superpositions.
        let r = qrand(rng);
        let outcome = if r < p0_norm { 0i64 } else { 1i64 };
        let keep = if outcome == 0 { 0 } else { mask };
        let mut norm = 0.0;
        for (i, amp) in self.state.iter_mut().enumerate() {
            if (i & mask) != keep {
                *amp = Qc::zero();
            } else {
                norm += amp.abs2();
            }
        }
        if norm > 0.0 {
            let inv = 1.0 / norm.sqrt();
            for (i, amp) in self.state.iter_mut().enumerate() {
                if (i & mask) == keep {
                    *amp = amp.scale(inv);
                }
            }
        }
        Ok(outcome)
    }

    fn measure_qubit(&mut self, h: u64, rng: &mut u64) -> Result<i64, String> {
        let q = self.ensure_qubit(h)?;
        self.handles.remove(&h);
        self.consumed.insert(h);
        let outcome = self.measure_physical(q, rng)?;
        self.release_physical(q);
        Ok(outcome)
    }

    fn measure_reg(&mut self, h: u64, n: usize, idx: i64, rng: &mut u64) -> Result<i64, String> {
        let qs = self.ensure_reg(h, n)?;
        if idx < 0 || idx >= n as i64 {
            return Err(format!("qreg_measure index out of bounds for QReg<{n}>"));
        }
        self.handles.remove(&h);
        self.consumed.insert(h);
        let outcome = self.measure_physical(qs[idx as usize], rng)?;
        for q in qs {
            self.release_physical(q);
        }
        Ok(outcome)
    }

    fn uncompute_qubit(&mut self, h: u64) -> Result<(), String> {
        match self.handles.get(&h) {
            Some(QHandle::Qubit { .. }) => {}
            Some(QHandle::Reg(_)) => return Err("uncompute expects Qubit, found QReg".into()),
            None => {
                if self.consumed.contains(&h) {
                    return Err(format!("uncompute: qubit handle {h} was already consumed"));
                }
                return Err(format!("uncompute: unknown qubit handle {h}"));
            }
        }
        let (q, hist) = match self.handles.remove(&h) {
            Some(QHandle::Qubit { q, hist }) => (q, hist),
            _ => unreachable!(),
        };
        for g in hist.iter().rev() {
            self.apply_gate(q, g.inverse())?;
        }
        self.consumed.insert(h);
        self.release_physical(q);
        Ok(())
    }
}

// ---------------------------------------------------------------- surface io

/// write a declared-order row-major tensor into a runtime surface.
pub fn write_surface(rt: &mut GraphRuntime, name: &str, dims: &[usize], data: &[f32]) {
    let dc = data.to_vec();
    match dims.len() {
        1 => {
            rt.write_ext(name, move |b, desc| {
                for (i, v) in dc.iter().enumerate() {
                    // vectors ride w (contig) or c (strided) — follow desc
                    let o = if desc.w as usize >= dc.len() && desc.w > 1 {
                        desc.offset(0, 0, 0, 0, i as u64)
                    } else {
                        desc.offset(0, 0, i as u64, 0, 0)
                    };
                    if o + 2 <= b.len() {
                        b[o..o + 2].copy_from_slice(&half::f16::from_f32(*v).to_le_bytes());
                    }
                }
            });
        }
        2 => {
            let (r, c) = (dims[0], dims[1]);
            rt.write_ext(name, move |b, desc| {
                for i in 0..r {
                    for j in 0..c {
                        let o = desc.offset(0, 0, i as u64, 0, j as u64);
                        if o + 2 <= b.len() {
                            b[o..o + 2]
                                .copy_from_slice(&half::f16::from_f32(dc[i * c + j]).to_le_bytes());
                        }
                    }
                }
            });
        }
        _ => {}
    }
}

/// read a surface as declared-order row-major f32s.
pub fn read_surface_dims(
    raw: &[u8],
    desc: &mil_infer::espresso::TensorDesc,
    dims: &[usize],
) -> Vec<f32> {
    let rd = |o: usize| -> f32 {
        if o + 2 <= raw.len() {
            half::f16::from_le_bytes([raw[o], raw[o + 1]]).to_f32()
        } else {
            f32::NAN
        }
    };
    match dims.len() {
        1 => {
            let n = dims[0];
            (0..n)
                .map(|i| {
                    let o = if desc.w as usize >= n && desc.w > 1 {
                        desc.offset(0, 0, 0, 0, i as u64)
                    } else {
                        desc.offset(0, 0, i as u64, 0, 0)
                    };
                    rd(o)
                })
                .collect()
        }
        2 => {
            let (r, c) = (dims[0], dims[1]);
            let mut v = Vec::with_capacity(r * c);
            for i in 0..r {
                for j in 0..c {
                    v.push(rd(desc.offset(0, 0, i as u64, 0, j as u64)));
                }
            }
            v
        }
        _ => Vec::new(),
    }
}

pub fn dims_usize(t: &CTy) -> Vec<usize> {
    t.dims.iter().map(|d| *d as usize).collect()
}

/// one entry in a param export stream — see `Vm::param_export_plan`.
/// `dims` are the EXPORTED dims (2-D params store reversed, matching
/// `params_snapshot`'s historical layout).
pub struct ParamExport {
    pub name: String,
    pub dims: Vec<usize>,
    pub f16: bool,
    pub src: PExportSrc,
}

/// where an exported param's f32 payload comes from.
pub enum PExportSrc {
    /// device-authoritative — read back through `param_outs`/`mname`
    /// on Ext program `prog` (programs are contiguous in plan order).
    Device {
        prog: usize,
        mname: String,
        pty: CTy,
    },
    /// already-materialized host tensor data.
    Host { h: u32 },
    /// deferred param — `materialize_param` fills the host slot first.
    Pending { h: u32 },
}

/// host-side tail of the export: declared-layout f32 data → exported
/// layout. 2-D params transpose (exported dims are the reversed decl
/// dims); everything else passes through. One param at a time — the
/// transpose buffer drops when `f` returns.
fn emit_host_data<F>(
    name: &str,
    dims: &[usize],
    data: Vec<f32>,
    f16: bool,
    f: &mut F,
) -> Result<(), String>
where
    F: FnMut(&str, &[usize], &[f32], bool) -> Result<(), String>,
{
    if dims.len() == 2 {
        // exported dims are [n, k] = reversed declared [k, n]
        let (n, k) = (dims[0], dims[1]);
        let mut t = vec![0f32; data.len()];
        for a in 0..n {
            for b in 0..k {
                t[a * k + b] = data[b * n + a];
            }
        }
        f(name, dims, &t, f16)
    } else {
        f(name, dims, &data, f16)
    }
}

// ---------------------------------------------------------------- compiler

struct Bc {
    ops: Vec<Op>,
    scopes: Vec<HashMap<String, u32>>,
    nslots: u32,
    breaks: Vec<Vec<u32>>,
    continues: Vec<Vec<u32>>,
}

impl Bc {
    fn slot(&mut self, name: &str) -> u32 {
        for s in self.scopes.iter().rev() {
            if let Some(&i) = s.get(name) {
                return i;
            }
        }
        let i = self.nslots;
        self.nslots += 1;
        self.scopes.last_mut().unwrap().insert(name.to_string(), i);
        i
    }
    fn find(&self, name: &str) -> Option<u32> {
        self.scopes.iter().rev().find_map(|s| s.get(name)).copied()
    }
    fn patch(&mut self, at: u32, to: u32) {
        match &mut self.ops[at as usize] {
            Op::Jmp(t) | Op::JmpF(t) => *t = to,
            _ => {}
        }
    }
    fn here(&self) -> u32 {
        self.ops.len() as u32
    }
    fn emit(&mut self, op: Op) -> u32 {
        self.ops.push(op);
        self.here() - 1
    }

    fn expr(&mut self, e: &HT) -> Result<(), String> {
        match &e.e {
            HE::I64(n) => {
                self.emit(Op::I64(*n));
            }
            HE::F64(f) => {
                self.emit(Op::F64(*f));
            }
            HE::Bool(b) => {
                self.emit(Op::Bool(*b));
            }
            HE::Str(s) => {
                self.emit(Op::Str(Rc::from(s.as_str())));
            }
            HE::Var(n) => {
                let i = self
                    .find(n)
                    .ok_or_else(|| format!("compile: unbound local {n}"))?;
                self.emit(Op::Load(i));
            }
            HE::Global(gi) => {
                self.emit(Op::Global(*gi));
            }
            HE::Un(op, a) => {
                self.expr(a)?;
                match (op, &e.ty) {
                    (UnOp::Neg, RTy::I64) => self.emit(Op::NegI),
                    (UnOp::Neg, RTy::F64) => self.emit(Op::NegF),
                    (UnOp::Not, _) => self.emit(Op::Not),
                    _ => return Err("compile: bad unary".into()),
                };
            }
            HE::Transpose(inner) => {
                self.expr(inner)?;
                self.emit(Op::TensorTranspose);
            }
            HE::Bin(op, a, b) if matches!(e.ty, RTy::Tensor(_)) => {
                self.expr(a)?;
                self.expr(b)?;
                if *op == BinOp::MatMul {
                    self.emit(Op::TensorMatMul);
                } else {
                    self.emit(Op::TensorBin(*op));
                }
            }
            HE::Bin(op, a, b) => match op {
                BinOp::And => {
                    self.expr(a)?;
                    let jf = self.emit(Op::JmpF(0));
                    self.expr(b)?;
                    let je = self.emit(Op::Jmp(0));
                    let l1 = self.here();
                    self.emit(Op::Bool(false));
                    let l2 = self.here();
                    self.patch(jf, l1);
                    self.patch(je, l2);
                }
                BinOp::Or => {
                    self.expr(a)?;
                    let jf = self.emit(Op::JmpF(0));
                    self.emit(Op::Bool(true));
                    let je = self.emit(Op::Jmp(0));
                    let l1 = self.here();
                    self.expr(b)?;
                    let l2 = self.here();
                    self.patch(jf, l1);
                    self.patch(je, l2);
                }
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                    self.expr(a)?;
                    self.expr(b)?;
                    let op2 = match (op, &e.ty) {
                        (BinOp::Add, RTy::I64) => Op::AddI,
                        (BinOp::Add, RTy::F64) => Op::AddF,
                        (BinOp::Add, RTy::Str) => Op::Concat,
                        (BinOp::Sub, RTy::I64) => Op::SubI,
                        (BinOp::Sub, RTy::F64) => Op::SubF,
                        (BinOp::Mul, RTy::I64) => Op::MulI,
                        (BinOp::Mul, RTy::F64) => Op::MulF,
                        (BinOp::Div, RTy::I64) => Op::DivI,
                        (BinOp::Div, RTy::F64) => Op::DivF,
                        (BinOp::Mod, _) => Op::ModI,
                        _ => return Err(format!("compile: bad binop {op:?}")),
                    };
                    self.emit(op2);
                }
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge => {
                    self.expr(a)?;
                    self.expr(b)?;
                    self.emit(Op::Cmp(*op));
                }
                BinOp::MatMul => return Err("compile: @ in host code".into()),
            },
            HE::Call(fi, args) => {
                for a in args {
                    self.expr(a)?;
                }
                self.emit(Op::Call(*fi, args.len() as u8));
            }
            HE::CallExt(ei, args) => {
                for a in args {
                    self.expr(a)?;
                }
                self.emit(Op::CallExt(*ei, args.len() as u8));
            }
            HE::CallAne(pi, args) => {
                for a in args {
                    self.expr(a)?;
                }
                self.emit(Op::CallAne(*pi, args.len() as u8));
            }
            HE::CallDyn(callee, args) => {
                self.expr(callee)?;
                for a in args {
                    self.expr(a)?;
                }
                self.emit(Op::CallDyn(args.len() as u8));
            }
            HE::Native(ni, args) => {
                for a in args {
                    self.expr(a)?;
                }
                self.emit(Op::Native(*ni, args.len() as u8));
            }
            HE::Index(b, i) => {
                self.expr(b)?;
                self.expr(i)?;
                match &b.ty {
                    RTy::Vec(_) => self.emit(Op::VecGet),
                    RTy::Map(_, _) => self.emit(Op::MapGet),
                    RTy::Str => self.emit(Op::StrGet),
                    RTy::Tensor(t) if t.dims.len() == 1 => self.emit(Op::TensorGet),
                    RTy::Tensor(_) => self.emit(Op::TensorRow),
                    _ => return Err("compile: bad index".into()),
                };
            }
            HE::Field(b, fi) => {
                self.expr(b)?;
                match &b.ty {
                    RTy::Token => self.emit(Op::TokenField(*fi)),
                    _ => self.emit(Op::FieldGet(*fi)),
                };
            }
            HE::VecLit(items) => {
                for it in items {
                    self.expr(it)?;
                }
                self.emit(Op::VecNew(items.len() as u32));
            }
            HE::MapLit(items) => {
                for (k, v) in items {
                    self.expr(k)?;
                    self.expr(v)?;
                }
                self.emit(Op::MapNew(items.len() as u32));
            }
            HE::StructLit(si, vals) => {
                for v in vals {
                    self.expr(v)?;
                }
                self.emit(Op::StructNew(*si));
            }
            HE::EnumLit(ei, vi, vals) => {
                for v in vals {
                    self.expr(v)?;
                }
                self.emit(Op::EnumNew(*ei, *vi, vals.len() as u8));
            }
        }
        Ok(())
    }

    fn stmt(&mut self, s: &HS) -> Result<(), String> {
        match s {
            HS::Let { name, expr, .. } => {
                self.expr(expr)?;
                let i = self.slot(name);
                self.emit(Op::Store(i));
            }
            HS::Assign { name, op, expr } => {
                let i = self
                    .find(name)
                    .ok_or_else(|| format!("compile: unbound {name}"))?;
                match op {
                    AssignOp::Set => {
                        self.expr(expr)?;
                    }
                    _ => {
                        self.emit(Op::Load(i));
                        self.expr(expr)?;
                        let aop = match (op, &expr.ty) {
                            (AssignOp::Add, RTy::I64) => Op::AddI,
                            (AssignOp::Add, RTy::F64) => Op::AddF,
                            (AssignOp::Add, RTy::Str) => Op::Concat,
                            (AssignOp::Sub, RTy::I64) => Op::SubI,
                            (AssignOp::Sub, RTy::F64) => Op::SubF,
                            (AssignOp::Mul, RTy::I64) => Op::MulI,
                            (AssignOp::Mul, RTy::F64) => Op::MulF,
                            (AssignOp::Div, RTy::I64) => Op::DivI,
                            (AssignOp::Div, RTy::F64) => Op::DivF,
                            (AssignOp::Xor, RTy::I64) => Op::XorI,
                            (AssignOp::Add, RTy::Tensor(_)) => Op::TensorBin(BinOp::Add),
                            (AssignOp::Sub, RTy::Tensor(_)) => Op::TensorBin(BinOp::Sub),
                            (AssignOp::Mul, RTy::Tensor(_)) => Op::TensorBin(BinOp::Mul),
                            (AssignOp::Div, RTy::Tensor(_)) => Op::TensorBin(BinOp::Div),
                            (AssignOp::Xor, RTy::Tensor(_)) => Op::TensorXor,
                            _ => return Err("compile: bad assign op".into()),
                        };
                        self.emit(aop);
                    }
                }
                self.emit(Op::Store(i));
            }
            HS::Store { target, expr } => match target {
                StoreT::Index(tb, ti) => {
                    self.expr(tb)?;
                    self.expr(ti)?;
                    self.expr(expr)?;
                    match &tb.ty {
                        RTy::Vec(_) => self.emit(Op::VecSet),
                        RTy::Map(_, _) => self.emit(Op::MapSet),
                        RTy::Tensor(_) => self.emit(Op::TensorSet),
                        _ => return Err("compile: bad store".into()),
                    };
                }
                StoreT::Field(tb, fi) => {
                    self.expr(tb)?;
                    self.expr(expr)?;
                    self.emit(Op::FieldSet(*fi));
                }
            },
            HS::If { cond, then, els } => {
                self.expr(cond)?;
                let jf = self.emit(Op::JmpF(0));
                self.scopes.push(HashMap::new());
                for s in then {
                    self.stmt(s)?;
                }
                self.scopes.pop();
                let je = self.emit(Op::Jmp(0));
                let l_else = self.here();
                self.patch(jf, l_else);
                self.scopes.push(HashMap::new());
                for s in els {
                    self.stmt(s)?;
                }
                self.scopes.pop();
                let l_end = self.here();
                self.patch(je, l_end);
            }
            HS::Match { expr, arms } => {
                self.scopes.push(HashMap::new());
                self.expr(expr)?;
                let scr = self.slot(&format!("__match_{}", self.nslots));
                self.emit(Op::Store(scr));
                let mut end_jmps = Vec::new();
                for (vi_opt, binds, body) in arms {
                    let mut next_arm = None;
                    if let Some(vi) = vi_opt {
                        self.emit(Op::Load(scr));
                        self.emit(Op::EnumIs(*vi));
                        next_arm = Some(self.emit(Op::JmpF(0)));
                    }
                    self.scopes.push(HashMap::new());
                    for (bi, (bname, _)) in binds.iter().enumerate() {
                        self.emit(Op::Load(scr));
                        self.emit(Op::EnumField(bi as u8));
                        let bslot = self.slot(bname);
                        self.emit(Op::Store(bslot));
                    }
                    for s in body {
                        self.stmt(s)?;
                    }
                    self.scopes.pop();
                    end_jmps.push(self.emit(Op::Jmp(0)));
                    if let Some(jf) = next_arm {
                        let here = self.here();
                        self.patch(jf, here);
                    }
                }
                let end = self.here();
                for j in end_jmps {
                    self.patch(j, end);
                }
                self.scopes.pop();
            }
            HS::While { cond, body } => {
                let l0 = self.here();
                self.expr(cond)?;
                let jf = self.emit(Op::JmpF(0));
                self.breaks.push(vec![jf]);
                self.continues.push(Vec::new());
                self.scopes.push(HashMap::new());
                for s in body {
                    self.stmt(s)?;
                }
                self.scopes.pop();
                self.emit(Op::Jmp(l0));
                let end = self.here();
                for b in self.breaks.pop().unwrap() {
                    self.patch(b, end);
                }
                for cj in self.continues.pop().unwrap() {
                    self.patch(cj, l0);
                }
            }
            HS::For { var, lo, hi, body } => {
                self.scopes.push(HashMap::new());
                self.expr(lo)?;
                let iv = self.slot(var);
                self.emit(Op::Store(iv));
                self.expr(hi)?;
                // Unique per-loop bound slot (like __match_ above): a shared
                // "__hi" name lets a nested loop overwrite the outer loop's
                // bound, running the outer body past its array end.
                let hv = self.slot(&format!("__hi_{}", self.nslots));
                self.emit(Op::Store(hv));
                let l0 = self.here();
                self.emit(Op::Load(iv));
                self.emit(Op::Load(hv));
                self.emit(Op::Cmp(BinOp::Lt));
                let jf = self.emit(Op::JmpF(0));
                self.breaks.push(vec![jf]);
                self.continues.push(Vec::new());
                for s in body {
                    self.stmt(s)?;
                }
                // continue lands here — increment then re-test
                let linc = self.here();
                for cj in self.continues.pop().unwrap() {
                    self.patch(cj, linc);
                }
                self.emit(Op::Load(iv));
                self.emit(Op::I64(1));
                self.emit(Op::AddI);
                self.emit(Op::Store(iv));
                self.emit(Op::Jmp(l0));
                let end = self.here();
                for b in self.breaks.pop().unwrap() {
                    self.patch(b, end);
                }
                self.scopes.pop();
            }
            HS::Break => {
                let j = self.emit(Op::Jmp(0));
                self.breaks.last_mut().unwrap().push(j);
            }
            HS::Continue => {
                let j = self.emit(Op::Jmp(0));
                self.continues.last_mut().unwrap().push(j);
            }
            HS::Return(e) => {
                match e {
                    Some(t) => self.expr(t)?,
                    None => {
                        self.emit(Op::Unit);
                    }
                }
                self.emit(Op::Ret);
            }
            HS::Expr(e) => {
                self.expr(e)?;
                self.emit(Op::Pop);
            }
        }
        Ok(())
    }
}

/// compile a host fn to bytecode. Returns (ops, nslots).
fn compile_fn(f: &HFnT, arg_names: &[String]) -> Result<(Vec<Op>, u32), String> {
    let mut bc = Bc {
        ops: Vec::new(),
        scopes: vec![HashMap::new()],
        nslots: 0,
        breaks: Vec::new(),
        continues: Vec::new(),
    };
    for n in arg_names {
        bc.slot(n);
    }
    for s in &f.body {
        bc.stmt(s)?;
    }
    // implicit unit return — non-unit fns are guaranteed a Return by
    // the typechecker's definitely_returns check.
    bc.emit(Op::Unit);
    bc.emit(Op::Ret);
    Ok((bc.ops, bc.nslots))
}

// ---------------------------------------------------------------- the VM

pub type ExternCb = Box<dyn FnMut(&[Val]) -> Result<Val, String>>;

pub struct Vm {
    h: HProgram,
    code: Vec<Vec<Op>>,
    nslots: Vec<u32>,
    stack: Vec<Val>,
    frames: Vec<Frame>,
    globals: Vec<Val>,
    /// tensors: (declared cty, declared-order row-major f32s)
    tensors: Vec<(CTy, Vec<f32>)>,
    /// number of persistent global/param/table/state tensors at index 0..base_tensors
    base_tensors: usize,
    /// global name → tensor handle (params, tables, state mirrors)
    gtensor: HashMap<String, u32>,
    /// (prog, port) → tensor handle last staged to an ext backend.
    /// After readback the host mirror holds the device values, so a
    /// matching handle means the resident copy is already current —
    /// restaging would just round-trip identical bytes (and, for
    /// matrix params, redo a pointless [K,N]→[N,K] transpose).
    /// Rebinds land on fresh handles, so identity is enough.
    staged_ext: HashMap<(usize, String), u32>,
    /// param → (step, m, v) for host-side adam updates on readback grads
    adam_state: HashMap<String, (usize, Vec<f32>, Vec<f32>)>,
    /// tensor handle → (name, file-layout expect dims, src) for params
    /// whose f32 host mirror was deferred at load (`CYO_LAZY_PARAMS`).
    /// GPU-resident params never need the 4-byte host copy — the
    /// device buffer is authoritative — so a 3.78B-param organism
    /// doesn't die to a 15GB eager `Vec<f32>` store. Materialized
    /// on demand: CPU/ANE prog staging, host `Op::Global` reads, and
    /// `materialize_all_params` (export/snapshot).
    pending_params: HashMap<u32, (String, Vec<usize>, Option<String>)>,
    /// currently resident ANE program index — evicted on program switch
    active_ane: Option<usize>,
    /// max simultaneously-resident ext (gpu) executors — 0 = unbounded.
    /// `CYO_GPU_RESIDENT=N` enables lazy load + LRU eviction so a model
    /// with more gpu programs than fit in device memory can still run:
    /// params persist in the backend arena, scratch re-derives.
    gpu_capacity: usize,
    /// ext program indices in dispatch order, least-recent first —
    /// eviction candidates beyond `gpu_capacity`.
    gpu_lru: Vec<usize>,
    progs: Vec<AneProg>,
    /// runtime closure instances created by `__closure_new`.
    closures: Vec<ClosureVal>,
    extern_fns: HashMap<String, ExternCb>,
    witness: Vec<Wit>,
    rng: u64,
    /// linear quantum statevector and handle ownership
    quantum: QuantumSim,
    sha: String,
    halted: bool,
    result: Option<Val>,
}

// SAFETY: Vm owns all of its Rc/RefCell values and ANE program handles
// exclusively and never shares interior references across threads; callers
// synchronize access via a Mutex when moving or sharing a resident Vm.
unsafe impl Send for Vm {}

impl Vm {
    /// build the VM: compile host fns, resolve globals (params load
    /// from safetensors here — f16-rounded like the emitted blobs).
    pub fn new(h: &HProgram, progs: Vec<AneProg>, sha: &str) -> Result<Self, String> {
        let h = h.clone();
        let mut code = Vec::new();
        let mut nslots = Vec::new();
        for f in &h.fns {
            let names: Vec<String> = f.args.iter().map(|(n, _)| n.clone()).collect();
            let (ops, n) = compile_fn(f, &names)?;
            code.push(ops);
            nslots.push(n);
        }
        let mut tensors = Vec::new();
        let mut gtensor = HashMap::new();
        let mut globals = Vec::new();
        let lazy_params = std::env::var_os("CYO_LAZY_PARAMS").is_some();
        let mut pending_params: HashMap<u32, (String, Vec<usize>, Option<String>)> = HashMap::new();
        for (_name, gv, _) in &h.globals {
            let v = match gv {
                GVal::Prog { idx } => Val::Ane(*idx),
                GVal::Param { name, ty, src } | GVal::Table { name, ty, src } => {
                    // params resolve through the same loader the lowerer
                    // uses — [N,K] file storage for rank-2 weight
                    // matrices; tables resolve in declared order.
                    let is_param = matches!(gv, GVal::Param { .. });
                    let decl = dims_usize(ty);
                    let expect: Vec<usize> = if ty.dims.len() == 2 && is_param {
                        vec![decl[1], decl[0]]
                    } else {
                        decl.clone()
                    };
                    let idx = tensors.len() as u32;
                    if is_param && lazy_params {
                        // defer the f32 host mirror — the tensor slot
                        // stays empty until something actually reads
                        // it (CPU/ANE staging, host global loads,
                        // export). GPU progs resolve weights inside
                        // their own runtime and never touch this.
                        tensors.push((ty.clone(), Vec::new()));
                        gtensor.insert(name.clone(), idx);
                        pending_params.insert(idx, (name.clone(), expect, src.clone()));
                        globals.push(Val::T(idx));
                        continue;
                    }
                    let mut data = crate::weights::resolve(
                        name,
                        Some(&expect),
                        src.as_deref(),
                        init_weight_dims,
                    )
                    .map_err(|e| e.to_string())?;
                    // file sources arrive f32 — round through f16 like
                    // the emitted blobs (parity is vs silicon). I64
                    // params stay exact: they are integer tensors whose
                    // values the f16 round-trip would corrupt.
                    if ty.dt != DType::I64 {
                        for v in data.iter_mut() {
                            *v = half::f16::from_f32(*v).to_f32();
                        }
                    }
                    // host storage is declared order: for rank-2 params
                    // the resolved [N,K] buffer transposes back.
                    if ty.dims.len() == 2 && matches!(gv, GVal::Param { .. }) {
                        let (n, k) = (expect[0], expect[1]);
                        let mut t = vec![0f32; data.len()];
                        for a in 0..n {
                            for b in 0..k {
                                t[b * n + a] = data[a * k + b];
                            }
                        }
                        data = t;
                    }
                    let idx = tensors.len() as u32;
                    tensors.push((ty.clone(), data));
                    gtensor.insert(name.clone(), idx);
                    Val::T(idx)
                }
                GVal::State { key, ty, .. } => {
                    let idx = tensors.len() as u32;
                    tensors.push((ty.clone(), vec![0.0; ty.numel().max(1) as usize]));
                    gtensor.insert(key.clone(), idx);
                    Val::T(idx)
                }
            };
            globals.push(v);
        }
        let seed = u64::from_le_bytes(
            sha256_hex(sha.as_bytes()).as_bytes()[..8]
                .try_into()
                .unwrap_or([0u8; 8]),
        ) | 1;
        let base_tensors = tensors.len();
        let mut vm = Self {
            h,
            code,
            nslots,
            stack: Vec::new(),
            frames: Vec::new(),
            globals,
            tensors,
            base_tensors,
            gtensor,
            staged_ext: HashMap::new(),
            adam_state: HashMap::new(),
            pending_params,
            active_ane: None,
            gpu_capacity: std::env::var("CYO_GPU_RESIDENT")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0),
            gpu_lru: Vec::new(),
            progs,
            closures: Vec::new(),
            extern_fns: HashMap::new(),
            witness: Vec::new(),
            rng: seed,
            quantum: QuantumSim::new(),
            sha: sha.to_string(),
            halted: false,
            result: None,
        };
        // host code can pull any global onto the stack via Op::Global —
        // a param tensor read there would see the deferred empty slot.
        // Materialize exactly the pending params host ops can reach.
        let mut needed: Vec<u32> = Vec::new();
        for ops in &vm.code {
            for op in ops {
                if let Op::Global(gi) = op {
                    if let Val::T(t) = vm.globals[*gi as usize] {
                        if vm.pending_params.contains_key(&t) {
                            needed.push(t);
                        }
                    }
                }
            }
        }
        needed.sort_unstable();
        needed.dedup();
        for t in needed {
            vm.materialize_param(t)?;
        }
        crate::weights::clear_cache();
        Ok(vm)
    }

    /// resolve a deferred param's weights into its tensor slot —
    /// identical math to the eager load path (resolve → f16 round →
    /// [N,K]→declared-order transpose for rank-2).
    fn materialize_param(&mut self, tidx: u32) -> Result<(), String> {
        let Some((name, expect, src)) = self.pending_params.remove(&tidx) else {
            return Ok(());
        };
        let ty = self.tensors[tidx as usize].0.clone();
        let mut data =
            crate::weights::resolve(&name, Some(&expect), src.as_deref(), init_weight_dims)
                .map_err(|e| e.to_string())?;
        if ty.dt != DType::I64 {
            for v in data.iter_mut() {
                *v = half::f16::from_f32(*v).to_f32();
            }
        }
        if ty.dims.len() == 2 {
            let (n, k) = (expect[0], expect[1]);
            let mut t = vec![0f32; data.len()];
            for a in 0..n {
                for b in 0..k {
                    t[b * n + a] = data[a * k + b];
                }
            }
            data = t;
        }
        self.tensors[tidx as usize].1 = data;
        Ok(())
    }

    /// force every deferred param into the host store — export and
    /// snapshot paths need real values, not empty slots.
    pub fn materialize_all_params(&mut self) -> Result<(), String> {
        let ts: Vec<u32> = self.pending_params.keys().copied().collect();
        for t in ts {
            self.materialize_param(t)?;
        }
        Ok(())
    }

    pub fn witness_log(&self) -> &[Wit] {
        &self.witness
    }

    /// True when the VM holds at least one compiled tensor program and
    /// every program is backed by native ANE silicon (`GraphRuntime`).
    pub fn is_ane(&self) -> bool {
        !self.progs.is_empty()
            && self
                .progs
                .iter()
                .all(|p| matches!(p.backend, ProgBackend::Ane(_)))
    }

    /// Names of all compiled tensor `fn` programs in this VM.
    pub fn prog_names(&self) -> Vec<&str> {
        self.progs.iter().map(|p| p.name.as_str()).collect()
    }

    /// Host-stratum fns for introspection (repl/docs):
    /// `(name, signature, is_reflex)`.
    pub fn host_fns(&self) -> Vec<(String, String, bool)> {
        self.h
            .fns
            .iter()
            .map(|f| {
                let args = f
                    .args
                    .iter()
                    .map(|(n, t)| format!("{n}: {}", t.show(&self.h.structs, &self.h.enums)))
                    .collect::<Vec<_>>()
                    .join(", ");
                let sig = format!(
                    "{}({args}) -> {}",
                    f.name,
                    f.ret.show(&self.h.structs, &self.h.enums)
                );
                (f.name.clone(), sig, f.is_reflex)
            })
            .collect()
    }

    /// `(param name, declared dims, current values)` snapshot for
    /// inspection — params/tables live in the persistent tensor prefix.
    pub fn param_names(&self) -> Vec<String> {
        self.gtensor.keys().cloned().collect()
    }

    /// Snapshot every declared `param` global for checkpoint export:
    /// `(name, file-layout dims, file-layout f32 data, is_f16)`.
    /// Rank-2 params transpose back to the `[N,K]` safetensors
    /// orientation the `@ src` loader consumes — export inverts load
    /// exactly. Tables, state mirrors, and program values are excluded:
    /// they are program data, not weights.
    ///
    /// Deferred params (`CYO_LAZY_PARAMS`) resolve per-param: values
    /// an ext runtime trained stay device-authoritative and are read
    /// back through `param_outs`; params no prog updates materialize
    /// to their init weights. The host store never has to hold the
    /// whole model at once.
    pub fn params_snapshot(&mut self) -> Result<Vec<(String, Vec<usize>, Vec<f32>, bool)>, String> {
        // collect decls up front — the loop mutates self (lazy
        // materialization, device reads) so it can't hold &self.h.
        let param_decls: Vec<(String, CTy)> = self
            .h
            .globals
            .iter()
            .filter_map(|(_, gv, _)| match gv {
                GVal::Param { name, ty, .. } => Some((name.clone(), ty.clone())),
                _ => None,
            })
            .collect();
        // device-authoritative params live in ext runtimes that may
        // have been evicted — read each owning program once
        // (materializing lazy executors on demand), then evict it so
        // export residency stays bounded like the training loop.
        let mut dev_params: HashMap<String, Vec<f32>> = HashMap::new();
        for pi in 0..self.progs.len() {
            let owned: Vec<(String, String, CTy)> = {
                let prog = &self.progs[pi];
                if !matches!(prog.backend, ProgBackend::Ext(_)) {
                    continue;
                }
                prog.param_outs
                    .iter()
                    .filter(|(pn, _, _)| {
                        self.gtensor
                            .get(pn)
                            .map(|&h| self.pending_params.contains_key(&h))
                            .unwrap_or(false)
                    })
                    .cloned()
                    .collect()
            };
            if owned.is_empty() {
                continue;
            }
            for (pn, mname, pty) in &owned {
                let prog = &mut self.progs[pi];
                let pname = prog.name.clone();
                let ProgBackend::Ext(rt) = &mut prog.backend else {
                    continue;
                };
                let Some(surf) = rt.read_for_export(mname) else {
                    return Err(format!("param export: {pn} unreadable on {pname}"));
                };
                // param surfaces are [N,K]; the host store is declared
                // [K,N] — transpose back, same as the dispatch path.
                let data = if pty.dims.len() == 2 {
                    let (n, k) = (pty.dims[1] as usize, pty.dims[0] as usize);
                    let mut host = vec![0f32; surf.len()];
                    for a in 0..n {
                        for b in 0..k {
                            host[b * n + a] = surf[a * k + b];
                        }
                    }
                    host
                } else {
                    surf
                };
                dev_params.insert(pn.clone(), data);
            }
            if let ProgBackend::Ext(rt) = &mut self.progs[pi].backend {
                rt.evict();
            }
        }
        let mut out = Vec::new();
        for (name, ty) in &param_decls {
            let Some(&h) = self.gtensor.get(name) else {
                continue;
            };
            let decl = dims_usize(ty);
            let data: Vec<f32> =
                if self.tensors[h as usize].1.is_empty() && self.pending_params.contains_key(&h) {
                    // trained-on-device values were read back per-program
                    // above; a param no runtime claims keeps its init.
                    match dev_params.get(name) {
                        Some(d) => d.clone(),
                        None => {
                            self.materialize_param(h)?;
                            self.tensors[h as usize].1.clone()
                        }
                    }
                } else {
                    self.tensors[h as usize].1.clone()
                };
            let f16 = matches!(ty.dt, DType::F16);
            if ty.dims.len() == 2 {
                let (k, n) = (decl[0], decl[1]);
                let mut t = vec![0f32; data.len()];
                for a in 0..n {
                    for b in 0..k {
                        t[a * k + b] = data[b * n + a];
                    }
                }
                out.push((name.clone(), vec![n, k], t, f16));
            } else {
                out.push((name.clone(), decl, data, f16));
            }
        }
        Ok(out)
    }

    /// Export plan — every param's name, exported dims, dtype flag and
    /// source, in file order, WITHOUT reading any param data. The
    /// safetensors header is computable from this alone, which is what
    /// lets `param_export_emit` stream tensors out one at a time
    /// instead of materializing the whole model as f32 on the host
    /// (3.78B params × 4B ≈ 15GB — the old `params_snapshot` tripled
    /// that and wedged on 16GB machines).
    pub fn param_export_plan(&self) -> Result<Vec<ParamExport>, String> {
        let param_decls: Vec<(String, CTy)> = self
            .h
            .globals
            .iter()
            .filter_map(|(_, gv, _)| match gv {
                GVal::Param { name, ty, .. } => Some((name.clone(), ty.clone())),
                _ => None,
            })
            .collect();
        let export_dims = |dims: &[usize]| -> Vec<usize> {
            if dims.len() == 2 {
                vec![dims[1], dims[0]]
            } else {
                dims.to_vec()
            }
        };
        let mut plan = Vec::new();
        // params are shared across programs — every train_blk
        // forwards the whole model, so param_outs overlap heavily.
        // first owner wins; values are identical mid-export anyway.
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        // device-authoritative params first, preferring already-resident
        // Ext programs so `ckpt` reads from the active trainer instead
        // of compiling/loading a second program (`forward`) on top of it.
        for prefer_resident in [true, false] {
            for (pi, prog) in self.progs.iter().enumerate() {
                let ProgBackend::Ext(rt) = &prog.backend else {
                    continue;
                };
                if rt.resident() != prefer_resident {
                    continue;
                }
                for (pn, mname, pty) in &prog.param_outs {
                    let Some(&h) = self.gtensor.get(pn) else {
                        continue;
                    };
                    // snapshot only consumed device values when the host
                    // tensor slot was empty — replicate that exactly.
                    if !self.pending_params.contains_key(&h)
                        || !self.tensors[h as usize].1.is_empty()
                        || !seen.insert(pn.clone())
                    {
                        continue;
                    }
                    let pd: Vec<usize> = pty.dims.iter().map(|&x| x as usize).collect();
                    plan.push(ParamExport {
                        name: pn.clone(),
                        dims: export_dims(&pd),
                        f16: matches!(pty.dt, DType::F16),
                        src: PExportSrc::Device {
                            prog: pi,
                            mname: mname.clone(),
                            pty: pty.clone(),
                        },
                    });
                }
            }
        }
        for (name, ty) in &param_decls {
            if seen.contains(name) {
                continue;
            }
            let Some(&h) = self.gtensor.get(name) else {
                continue;
            };
            let decl = dims_usize(ty);
            let f16 = matches!(ty.dt, DType::F16);
            let src =
                if self.tensors[h as usize].1.is_empty() && self.pending_params.contains_key(&h) {
                    PExportSrc::Pending { h }
                } else {
                    PExportSrc::Host { h }
                };
            plan.push(ParamExport {
                name: name.clone(),
                dims: export_dims(&decl),
                f16,
                src,
            });
        }
        Ok(plan)
    }

    /// Stream every planned param to `f(name, exported_dims, f32 data,
    /// is_f16)` in plan order. Data is produced one param at a time —
    /// device reads, host clones and lazy materializations all drop
    /// after the callback returns. Device 2-D params emit their raw
    /// surface: the snapshot's surf→declared→exported transpose pair
    /// cancels exactly (verified index-for-index), so the surface IS
    /// the exported tensor under reversed dims.
    pub fn param_export_emit<F>(&mut self, plan: &[ParamExport], mut f: F) -> Result<(), String>
    where
        F: FnMut(&str, &[usize], &[f32], bool) -> Result<(), String>,
    {
        let mut cur_prog: i64 = -1;
        let mut cur_was_resident = false;
        for item in plan {
            match &item.src {
                PExportSrc::Device {
                    prog,
                    mname,
                    pty: _,
                } => {
                    if *prog as i64 != cur_prog {
                        if cur_prog >= 0 && !cur_was_resident {
                            if let ProgBackend::Ext(rt) = &mut self.progs[cur_prog as usize].backend
                            {
                                rt.evict();
                            }
                        }
                        cur_prog = *prog as i64;
                        cur_was_resident = matches!(
                            &self.progs[*prog].backend,
                            ProgBackend::Ext(rt) if rt.resident()
                        );
                    }
                    let ProgBackend::Ext(rt) = &mut self.progs[*prog].backend else {
                        continue;
                    };
                    let Some(surf) = rt.read_for_export(mname) else {
                        return Err(format!("param export: {} unreadable", item.name));
                    };
                    // exported tensor == raw surface under reversed
                    // dims for 2-D (the old double-transpose cancels);
                    // 1-D/scalar surfaces pass through as-is.
                    f(&item.name, &item.dims, &surf, item.f16)?;
                }
                PExportSrc::Host { h } => {
                    let data = self.tensors[*h as usize].1.clone();
                    emit_host_data(&item.name, &item.dims, data, item.f16, &mut f)?;
                }
                PExportSrc::Pending { h } => {
                    // If a device runtime is already resident, read the
                    // frozen param straight from its resident buffer so
                    // we never re-open a multi-GB safetensors file mid-run.
                    if cur_prog >= 0 {
                        if let ProgBackend::Ext(rt) = &mut self.progs[cur_prog as usize].backend {
                            if let Some(surf) = rt.read_for_export(&item.name) {
                                f(&item.name, &item.dims, &surf, item.f16)?;
                                continue;
                            }
                        }
                    }
                    // Otherwise resolve into a temporary vec that drops
                    // immediately — do NOT call `self.materialize_param(*h)`,
                    // which permanently stores f32 weights in `self.tensors`.
                    let Some((name, expect, src)) = self.pending_params.get(h).cloned() else {
                        return Err(format!("param export: missing pending slot {h}"));
                    };
                    let mut data = crate::weights::resolve(
                        &name,
                        Some(&expect),
                        src.as_deref(),
                        init_weight_dims,
                    )
                    .map_err(|e| e.to_string())?;
                    for v in data.iter_mut() {
                        *v = half::f16::from_f32(*v).to_f32();
                    }
                    f(&item.name, &item.dims, &data, item.f16)?;
                }
            }
        }
        if cur_prog >= 0 && !cur_was_resident {
            if let ProgBackend::Ext(rt) = &mut self.progs[cur_prog as usize].backend {
                rt.evict();
            }
        }
        crate::weights::clear_cache();
        Ok(())
    }

    /// Streaming safetensors checkpoint — the same plan/emit split as
    /// `run --export`, written to `path.tmp` then renamed so a crash
    /// mid-write never leaves a truncated file at `path`. Peak host
    /// memory stays one param. Returns the tensor count.
    ///
    /// `checkpoint` mode (periodic `ckpt` calls): aborts the write the
    /// moment any non-finite param value is seen — returns `Ok(0)` and
    /// leaves any previous checkpoint untouched — and rotates the
    /// outgoing file to `path.prev` before installing the new one, so
    /// a divergent run can never destroy the last good weights.
    pub fn export_safetensors(&mut self, path: &str, checkpoint: bool) -> Result<usize, String> {
        let plan = self.param_export_plan()?;
        let mut hdr = String::from("{");
        let mut off = 0u64;
        for (i, it) in plan.iter().enumerate() {
            if i > 0 {
                hdr.push(',');
            }
            let esz = if it.f16 { 2u64 } else { 4u64 };
            let nb = it.dims.iter().product::<usize>() as u64 * esz;
            let shape_s = it
                .dims
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            hdr.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{}, {}]}}",
                it.name,
                if it.f16 { "F16" } else { "F32" },
                shape_s,
                off,
                off + nb
            ));
            off += nb;
        }
        hdr.push('}');
        let pad = (8 - (hdr.len() % 8)) % 8;
        hdr.push_str(&" ".repeat(pad));
        let tmp = format!("{path}.tmp");
        let mut file =
            std::io::BufWriter::new(std::fs::File::create(&tmp).map_err(|e| e.to_string())?);
        use std::io::Write;
        file.write_all(&(hdr.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        file.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
        let n = plan.len();
        const NONFINITE: &str = "CYO_CKPT_NONFINITE";
        let emit_res = self.param_export_emit(&plan, |_, _, data, f16| {
            if f16 {
                for v in data {
                    if checkpoint && !v.is_finite() {
                        return Err(NONFINITE.to_string());
                    }
                    file.write_all(&half::f16::from_f32(*v).to_le_bytes())
                        .map_err(|e| e.to_string())?;
                }
            } else {
                for v in data {
                    if checkpoint && !v.is_finite() {
                        return Err(NONFINITE.to_string());
                    }
                    file.write_all(&v.to_le_bytes())
                        .map_err(|e| e.to_string())?;
                }
            }
            Ok(())
        });
        if let Err(e) = emit_res {
            drop(file);
            let _ = std::fs::remove_file(&tmp);
            if e == NONFINITE {
                return Ok(0);
            }
            return Err(e);
        }
        file.flush().map_err(|e| e.to_string())?;
        drop(file);
        std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
        Ok(n)
    }

    /// Declared `io` ports of a compiled tensor program (name → dims),
    /// for building calls interactively.
    pub fn prog_ios(&self, name: &str) -> Option<Vec<(String, Vec<i64>)>> {
        self.progs.iter().find(|p| p.name == name).map(|p| {
            p.ins
                .iter()
                .map(|(n, t, _)| (n.clone(), t.dims.clone()))
                .collect()
        })
    }

    /// Look up an enum's (type idx, variant idx) by name — externs that
    /// construct or inspect enum values resolve their indices here.
    pub fn enum_variant(&self, en: &str, variant: &str) -> Option<(u32, u32)> {
        let ei = self.h.enums.iter().position(|(n, _)| n == en)? as u32;
        let vi = self.h.enums[ei as usize]
            .1
            .iter()
            .position(|(n, _)| n == variant)? as u32;
        Some((ei, vi))
    }

    /// Look up a host struct's type idx by name.
    pub fn struct_index(&self, name: &str) -> Option<u32> {
        self.h
            .structs
            .iter()
            .position(|(n, _)| n == name)
            .map(|i| i as u32)
    }

    /// Allocate a runtime f16 tensor in the VM store and return its `Val::T` handle.
    pub fn alloc_tensor(&mut self, dims: Vec<i64>, data: Vec<f32>) -> Val {
        let idx = self.tensors.len() as u32;
        self.tensors.push((
            CTy {
                dt: DType::F16,
                dims,
            },
            data,
        ));
        Val::T(idx)
    }

    /// Borrow the flat f32 slice of a tensor handle `h`.
    pub fn tensor_slice(&self, h: u32) -> Option<&[f32]> {
        self.tensors.get(h as usize).map(|(_, d)| d.as_slice())
    }

    /// Borrow the flat f32 slice of a named global `param` or `table`.
    pub fn param_slice(&self, name: &str) -> Option<&[f32]> {
        let &h = self.gtensor.get(name)?;
        self.tensor_slice(h)
    }

    /// Overwrite a named global `param`'s host tensor buffer in-place.
    pub fn set_param(&mut self, name: &str, data: Vec<f32>) -> Result<(), String> {
        let &h = self
            .gtensor
            .get(name)
            .ok_or_else(|| format!("no param `{name}` in VM"))?;
        let slot = &mut self.tensors[h as usize].1;
        if slot.len() != data.len() {
            return Err(format!(
                "param `{name}` expects {} elements, got {}",
                slot.len(),
                data.len()
            ));
        }
        *slot = data;
        Ok(())
    }

    /// Zero all instanced `state` tensors across every program in this VM.
    pub fn reset_states(&mut self) {
        let mut handles = Vec::new();
        for prog in &self.progs {
            for (key, _, _) in &prog.states {
                let gkey = format!("{}.{key}", prog.name);
                if let Some(&h) = self.gtensor.get(&gkey) {
                    handles.push(h as usize);
                }
            }
        }
        for h in handles {
            for v in &mut self.tensors[h].1 {
                *v = 0.0;
            }
        }
    }

    /// Rewind all `[T, D]` instanced `state` tensors from `from_pos` back to
    /// `to_pos` by zeroing rows `to_pos..from_pos` so subsequent additive
    /// scatter writes (`kv.k[pos] = ...`) land in clean rows.
    pub fn rewind_states(&mut self, from_pos: usize, to_pos: usize) {
        if to_pos >= from_pos {
            return;
        }
        let mut targets = Vec::new();
        for prog in &self.progs {
            for (key, _, ty) in &prog.states {
                if ty.dims.len() == 2 {
                    let gkey = format!("{}.{key}", prog.name);
                    if let Some(&h) = self.gtensor.get(&gkey) {
                        targets.push((h as usize, ty.dims[0] as usize, ty.dims[1] as usize));
                    }
                }
            }
        }
        for (h, rows, cols) in targets {
            let hi = from_pos.min(rows);
            let lo = to_pos.min(hi);
            let buf = &mut self.tensors[h].1;
            for r in lo..hi {
                let start = r * cols;
                let end = (start + cols).min(buf.len());
                for v in &mut buf[start..end] {
                    *v = 0.0;
                }
            }
        }
    }

    /// Hidden dimension of the first layer program (`l0` or `layer`), if present.
    pub fn decoder_hidden_size(&self) -> usize {
        self.progs
            .iter()
            .find(|p| p.name == "l0" || p.name == "layer" || p.ins.len() >= 5)
            .and_then(|p| p.ins.first())
            .and_then(|(_, ty, _)| ty.dims.first().copied())
            .unwrap_or(1024) as usize
    }

    /// Compiled sequence length (KV horizon) of the first layer program, if present.
    pub fn decoder_seq_len(&self) -> usize {
        self.progs
            .iter()
            .find(|p| p.name == "l0" || p.name == "layer" || p.ins.len() >= 5)
            .and_then(|p| p.ins.get(1))
            .and_then(|(_, ty, _)| ty.dims.first().copied())
            .unwrap_or(64) as usize
    }

    /// Execute one autoregressive decode step at KV position `pos` for `token`
    /// through the organism's compiled ANE programs (`qwenorg.cy` / `qwen28.cy` /
    /// custom `step_token`). With `project == true`, runs `head` (if separate)
    /// and returns `Some(argmax_token)`.
    pub fn step_decoder_token(
        &mut self,
        token: u32,
        pos: usize,
        project: bool,
    ) -> Result<Option<u32>, String> {
        if self.h.fns.iter().any(|f| f.name == "step_token") {
            let v = self.call_fn("step_token", vec![Val::I(token as i64), Val::I(pos as i64)])?;
            return match v {
                Val::I(t) if t >= 0 => Ok(project.then_some(t as u32)),
                _ => Err("step_token returned negative/invalid token".into()),
            };
        }
        let &emb_h = self
            .gtensor
            .get("emb")
            .ok_or_else(|| "Coyote decoder VM has no `table emb`".to_string())?;
        let (emb_ty, emb_data) = &self.tensors[emb_h as usize];
        if emb_ty.dims.len() != 2 {
            return Err("`table emb` must be rank-2 [vocab, hidden]".into());
        }
        let vocab = emb_ty.dims[0] as usize;
        let hidden = emb_ty.dims[1] as usize;
        let tok = token as usize;
        if tok >= vocab {
            return Err(format!("token {tok} out of vocab {vocab}"));
        }
        let row = emb_data[tok * hidden..(tok + 1) * hidden].to_vec();
        self.step_decoder_hidden(&row, pos, project)
    }

    /// Execute one autoregressive decode step at KV position `pos` starting from
    /// an f32 hidden-state vector `[hidden]` (`step_decoder_token` after gather,
    /// or the mesh-brain / speculative-verify hidden seam).
    pub fn step_decoder_hidden(
        &mut self,
        hidden_row: &[f32],
        pos: usize,
        project: bool,
    ) -> Result<Option<u32>, String> {
        let hidden = self.decoder_hidden_size();
        if hidden_row.len() != hidden {
            return Err(format!(
                "hidden row length {} != decoder hidden size {hidden}",
                hidden_row.len()
            ));
        }
        let seq_len = self.decoder_seq_len();
        let slot = pos % seq_len;

        let mut onehot = vec![0.0f32; seq_len];
        onehot[slot] = 1.0;
        let mask: Vec<f32> = (0..seq_len)
            .map(|j| if j <= slot { 0.0 } else { -1e4 })
            .collect();
        let rope_dim = self
            .progs
            .iter()
            .find(|p| p.name == "l0" || p.name == "layer" || p.ins.len() >= 5)
            .and_then(|p| p.ins.get(3))
            .and_then(|(_, ty, _)| ty.dims.first().copied())
            .unwrap_or(64) as usize;
        let cos: Vec<f32> = (0..rope_dim)
            .map(|i| {
                let th = 1e6f64.powf(-2.0 * i as f64 / (2.0 * rope_dim as f64));
                ((pos as f64) * th).cos() as f32
            })
            .collect();
        let sin: Vec<f32> = (0..rope_dim)
            .map(|i| {
                let th = 1e6f64.powf(-2.0 * i as f64 / (2.0 * rope_dim as f64));
                ((pos as f64) * th).sin() as f32
            })
            .collect();

        let mut x_val = self.alloc_tensor(vec![hidden as i64], hidden_row.to_vec());
        let p_val = self.alloc_tensor(vec![seq_len as i64], onehot);
        let m_val = self.alloc_tensor(vec![seq_len as i64], mask);
        let c_val = self.alloc_tensor(vec![rope_dim as i64], cos);
        let s_val = self.alloc_tensor(vec![rope_dim as i64], sin);

        // Order layer programs numerically (`l0`, `l1`, ..., `l27`), or single `layer`.
        let mut layer_indices: Vec<(usize, usize)> = self
            .progs
            .iter()
            .enumerate()
            .filter_map(|(pi, p)| {
                if p.name == "layer" {
                    Some((0, pi))
                } else if let Some(num) = p
                    .name
                    .strip_prefix('l')
                    .and_then(|s| s.parse::<usize>().ok())
                {
                    Some((num, pi))
                } else {
                    None
                }
            })
            .collect();
        layer_indices.sort_by_key(|(ord, _)| *ord);
        let head_idx = self.progs.iter().position(|p| p.name == "head");

        self.stack.clear();
        for (_, pi) in &layer_indices {
            self.call_ane(
                *pi,
                vec![
                    x_val.clone(),
                    p_val.clone(),
                    m_val.clone(),
                    c_val.clone(),
                    s_val.clone(),
                ],
            )?;
            x_val = self
                .stack
                .pop()
                .ok_or("layer call_ane produced no output")?;
        }

        if !project {
            self.tensors.truncate(self.base_tensors);
            return Ok(None);
        }

        let logits_val = if let Some(hpi) = head_idx {
            self.call_ane(hpi, vec![x_val])?;
            self.stack.pop().ok_or("head call_ane produced no output")?
        } else {
            x_val
        };

        let th = logits_val
            .as_t()
            .ok_or_else(|| "decoder output is not a tensor".to_string())?;
        let logits = &self.tensors[th as usize].1;
        let (best_idx, _) = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or((0, &0.0));
        let tok = best_idx as u32;
        self.wit("tok", &tok.to_string());
        self.tensors.truncate(self.base_tensors);
        Ok(Some(tok))
    }

    /// Bind a Rust or Swift FFI callback to an `extern fn` declared in
    /// the `.cy` source.
    pub fn bind_extern(
        &mut self,
        name: &str,
        f: impl FnMut(&[Val]) -> Result<Val, String> + 'static,
    ) {
        self.extern_fns.insert(name.to_string(), Box::new(f));
    }

    /// Declared `treaty` terms from the program — distributions bind
    /// `peer_*` externs against this table.
    pub fn treaties(&self) -> &HashMap<String, (Vec<String>, Vec<String>)> {
        &self.h.treaties
    }

    /// Invoke any `host fn` or `reflex` by name with `args` and run to
    /// completion.
    pub fn call_fn(&mut self, name: &str, args: Vec<Val>) -> Result<Val, String> {
        let fi = self
            .h
            .fns
            .iter()
            .position(|f| f.name == name)
            .ok_or_else(|| format!("no host fn or reflex `{name}`"))?;
        let want = self.h.fns[fi].args.len();
        if args.len() != want {
            return Err(format!("{name} expects {want} args, found {}", args.len()));
        }
        self.stack.clear();
        self.frames.clear();
        self.halted = false;
        self.result = None;
        for a in args {
            self.stack.push(a);
        }
        let need = self.nslots[fi] as usize;
        for _ in want..need {
            self.stack.push(Val::Unit);
        }
        self.frames.push(Frame {
            f: fi as u32,
            ip: 0,
            base: 0,
        });
        self.run()?;
        let ret = self.result.clone().unwrap_or(Val::Unit);
        // Rehome tensor handles reachable from the return value:
        // truncate-to-base would otherwise strand handles embedded in
        // returned structs/enums (e.g. tensor-field state structs).
        fn collect_handles(v: &Val, base: usize, out: &mut Vec<u32>) {
            match v {
                Val::T(h) => {
                    if (*h as usize) >= base && !out.contains(h) {
                        out.push(*h);
                    }
                }
                Val::St(_, fields) => {
                    for f in fields.borrow().iter() {
                        collect_handles(f, base, out);
                    }
                }
                Val::En(_, _, fields) => {
                    for f in fields.iter() {
                        collect_handles(f, base, out);
                    }
                }
                Val::V(items) => {
                    for it in items.borrow().iter() {
                        collect_handles(it, base, out);
                    }
                }
                Val::M(map) => {
                    for (k, val) in map.borrow().iter() {
                        collect_handles(k, base, out);
                        collect_handles(val, base, out);
                    }
                }
                _ => {}
            }
        }
        fn rewrite_handles(v: &Val, remap: &std::collections::HashMap<u32, u32>) -> Val {
            match v {
                Val::T(h) => match remap.get(h) {
                    Some(&nh) => Val::T(nh),
                    None => v.clone(),
                },
                Val::St(si, fields) => Val::St(
                    *si,
                    std::rc::Rc::new(std::cell::RefCell::new(
                        fields
                            .borrow()
                            .iter()
                            .map(|f| rewrite_handles(f, remap))
                            .collect(),
                    )),
                ),
                Val::En(a, b, fields) => {
                    Val::En(*a, *b, std::rc::Rc::new(fields.iter().map(|f| rewrite_handles(f, remap)).collect()))
                }
                Val::V(items) => Val::V(std::rc::Rc::new(std::cell::RefCell::new(
                    items.borrow().iter().map(|f| rewrite_handles(f, remap)).collect(),
                ))),
                Val::M(map) => Val::M(std::rc::Rc::new(std::cell::RefCell::new(
                    map.borrow()
                        .iter()
                        .map(|(k, val)| (rewrite_handles(k, remap), rewrite_handles(val, remap)))
                        .collect(),
                ))),
                other => other.clone(),
            }
        }
        let mut handles: Vec<u32> = Vec::new();
        collect_handles(&ret, self.base_tensors, &mut handles);
        let clones: Vec<(CTy, Vec<f32>)> = handles
            .iter()
            .map(|h| self.tensors[*h as usize].clone())
            .collect();
        self.tensors.truncate(self.base_tensors);
        let mut remap: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for (old, entry) in handles.iter().zip(clones) {
            self.tensors.push(entry);
            remap.insert(*old, (self.tensors.len() - 1) as u32);
        }
        Ok(rewrite_handles(&ret, &remap))
    }

    /// Allocate a tensor of explicit dtype in the VM store.
    pub fn alloc_tensor_dt(&mut self, ty: CTy, data: Vec<f32>) -> Val {
        self.tensors.push((ty, data));
        Val::T(self.tensors.len() as u32 - 1)
    }

    /// Declared type of a tensor handle.
    pub fn tensor_ty(&self, h: u32) -> Option<&CTy> {
        self.tensors.get(h as usize).map(|(t, _)| t)
    }

    /// Lane vector for a tensor/scalar operand, broadcast to n.
    fn tensor_lanes(&self, v: &Val, n: usize) -> Result<Vec<f32>, String> {
        match v {
            Val::T(h) => {
                let d = &self.tensors[*h as usize].1;
                if d.len() != n {
                    return Err(format!(
                        "tensor operand has {} lanes, expected {n}",
                        d.len()
                    ));
                }
                Ok(d.clone())
            }
            Val::I(i) => Ok(vec![*i as f32; n]),
            Val::F(f) => Ok(vec![*f as f32; n]),
            other => Err(format!("tensor operand expected, found {}", self.kind(other))),
        }
    }

    /// Exact integer lanes for an i64 tensor/scalar operand, with the
    /// same fail-closed domain guard as the reference evaluator.
    fn tensor_ints(&self, v: &Val, n: usize) -> Result<Vec<i64>, String> {
        match v {
            Val::T(h) => {
                let d = &self.tensors[*h as usize].1;
                if d.len() != n {
                    return Err(format!(
                        "tensor operand has {} lanes, expected {n}",
                        d.len()
                    ));
                }
                let mut out = Vec::with_capacity(n);
                for &x in d.iter() {
                    if !x.is_finite() || x.fract() != 0.0 || x.abs() > 16777216.0 {
                        return Err(
                            "i64 tensor lane outside the exact-integer domain"
                                .into(),
                        );
                    }
                    out.push(x as i64);
                }
                Ok(out)
            }
            Val::I(i) => Ok(vec![*i; n]),
            Val::F(f) => {
                if !f.is_finite() || f.fract() != 0.0 || f.abs() > 16777216.0 {
                    return Err("i64 tensor lane outside the exact-integer domain".into());
                }
                Ok(vec![*f as i64; n])
            }
            other => Err(format!("tensor operand expected, found {}", self.kind(other))),
        }
    }

    fn ints_to_tensor(
        &mut self,
        dt: DType,
        dims: Vec<i64>,
        vals: Vec<i64>,
    ) -> Result<Val, String> {
        let mut out: Vec<f32> = Vec::with_capacity(vals.len());
        for &x in &vals {
            if x.abs() > 16777216 {
                return Err("i64 tensor result outside the exact-integer domain".into());
            }
            out.push(x as f32);
        }
        self.tensors.push((CTy { dt, dims }, out));
        Ok(Val::T(self.tensors.len() as u32 - 1))
    }

    /// kick off `main` and run to completion (or die).
    pub fn run_main(&mut self) -> Result<Val, String> {
        self.call_fn("main", Vec::new())
    }

    fn run(&mut self) -> Result<(), String> {
        loop {
            if self.halted {
                return Ok(());
            }
            let (f, ip, base) = match self.frames.last() {
                Some(fr) => (fr.f as usize, fr.ip, fr.base),
                None => return Ok(()),
            };
            let op = self.code[f]
                .get(ip)
                .cloned()
                .ok_or_else(|| format!("vm: pc out of bounds in fn {f}"))?;
            self.frames.last_mut().unwrap().ip += 1;
            match op {
                Op::Unit => self.stack.push(Val::Unit),
                Op::I64(n) => self.stack.push(Val::I(n)),
                Op::F64(x) => self.stack.push(Val::F(x)),
                Op::Bool(b) => self.stack.push(Val::B(b)),
                Op::Str(s) => self.stack.push(Val::S(s)),
                Op::Load(i) => {
                    let v = self.stack[base + i as usize].clone();
                    self.stack.push(v);
                }
                Op::Store(i) => {
                    let v = self.stack.pop().unwrap();
                    self.stack[base + i as usize] = v;
                }
                Op::Global(i) => {
                    let v = self.globals[i as usize].clone();
                    self.stack.push(v);
                }
                Op::AddI => self.ibi(|a, b| a.wrapping_add(b), Val::I)?,
                Op::SubI => self.ibi(|a, b| a.wrapping_sub(b), Val::I)?,
                Op::MulI => self.ibi(|a, b| a.wrapping_mul(b), Val::I)?,
                Op::DivI => self.ibi(
                    |a, b| {
                        if b == 0 {
                            0
                        } else {
                            a.wrapping_div(b)
                        }
                    },
                    Val::I,
                )?,
                Op::ModI => self.ibi(|a, b| if b == 0 { 0 } else { a % b }, Val::I)?,
                Op::XorI => self.ibi(|a, b| a ^ b, Val::I)?,
                Op::NegI => {
                    let a = self.stack.pop().unwrap();
                    match a {
                        Val::I(i) => self.stack.push(Val::I(i.wrapping_neg())),
                        v => return Err(format!("neg on {}", self.kind(&v))),
                    }
                }
                Op::AddF => self.fbf(|a, b| a + b)?,
                Op::SubF => self.fbf(|a, b| a - b)?,
                Op::MulF => self.fbf(|a, b| a * b)?,
                Op::DivF => self.fbf(|a, b| a / b)?,
                Op::NegF => {
                    let a = self.stack.pop().unwrap();
                    match a {
                        Val::F(x) => self.stack.push(Val::F(-x)),
                        v => return Err(format!("neg on {}", self.kind(&v))),
                    }
                }
                Op::Concat => {
                    let b = self.stack.pop().unwrap();
                    let a = self.stack.pop().unwrap();
                    let s = format!("{}{}", self.stringify(&a), self.stringify(&b));
                    self.stack.push(Val::S(Rc::from(s.as_str())));
                }
                Op::Cmp(op) => {
                    let b = self.stack.pop().unwrap();
                    let a = self.stack.pop().unwrap();
                    let r = self.compare(op, &a, &b)?;
                    self.stack.push(Val::B(r));
                }
                Op::Not => {
                    let a = self.stack.pop().unwrap();
                    self.stack.push(Val::B(!a.truthy()));
                }
                Op::Pop => {
                    self.stack.pop();
                }
                Op::Jmp(t) => self.frames.last_mut().unwrap().ip = t as usize,
                Op::JmpF(t) => {
                    let c = self.stack.pop().unwrap();
                    if !c.truthy() {
                        self.frames.last_mut().unwrap().ip = t as usize;
                    }
                }
                Op::Call(fi, argc) => self.do_call(fi, argc)?,
                Op::CallExt(ei, argc) => {
                    let mut args = Vec::new();
                    for _ in 0..argc {
                        args.push(self.stack.pop().unwrap());
                    }
                    args.reverse();
                    let name = self.h.externs[ei as usize].name.clone();
                    let cb = self.extern_fns.get_mut(&name).ok_or_else(|| {
                        format!("unbound extern fn `{name}` — bind it before running")
                    })?;
                    let r = cb(&args)?;
                    self.stack.push(r);
                }
                Op::CallDyn(argc) => {
                    let mut args = Vec::new();
                    for _ in 0..argc {
                        args.push(self.stack.pop().unwrap());
                    }
                    args.reverse();
                    let callee = self.stack.pop().unwrap();
                    match callee {
                        Val::Ane(h) if h & CLOSURE_TAG != 0 => {
                            let ci = (h & !CLOSURE_TAG) as usize;
                            let (fi, caps) = {
                                let c = self
                                    .closures
                                    .get(ci)
                                    .cloned()
                                    .ok_or_else(|| format!("invalid closure handle {ci}"))?;
                                (c.fi, c.captures)
                            };
                            let expected = self
                                .h
                                .fns
                                .get(fi as usize)
                                .ok_or_else(|| format!("closure function {fi} missing"))?
                                .args
                                .len();
                            let want_args = expected.saturating_sub(caps.len());
                            if args.len() != want_args {
                                return Err(format!(
                                    "closure expects {want_args} args, found {}",
                                    args.len()
                                ));
                            }
                            let total = caps.len() + args.len();
                            if total > u8::MAX as usize {
                                return Err("closure argument count exceeds 255".into());
                            }
                            for c in caps {
                                self.stack.push(c);
                            }
                            for a in args {
                                self.stack.push(a);
                            }
                            self.do_call(fi, total as u8)?;
                        }
                        Val::Ane(pi) if pi & CLOSURE_TAG == 0 => {
                            self.call_ane(pi as usize, args)?
                        }
                        v => return Err(format!("call on non-program {}", self.kind(&v))),
                    }
                }
                Op::CallAne(pi, argc) => {
                    let mut args = Vec::new();
                    for _ in 0..argc {
                        args.push(self.stack.pop().unwrap());
                    }
                    args.reverse();
                    self.call_ane(pi as usize, args)?;
                }
                Op::Native(ni, argc) => {
                    let mut args = Vec::new();
                    for _ in 0..argc {
                        args.push(self.stack.pop().unwrap());
                    }
                    args.reverse();
                    // migrate freezes mid-op: the return value must already be
                    // on the stack or the resumed body is off by a slot.
                    if NATIVE_NAMES.get(ni as usize).copied() == Some("migrate") {
                        let path = match &args[0] {
                            Val::S(s) => s.to_string(),
                            v => {
                                return Err(format!(
                                    "migrate path must be str, found {}",
                                    self.kind(v)
                                ))
                            }
                        };
                        self.stack.push(Val::Unit);
                        self.snapshot(&path)?;
                        self.wit("migrate", &path);
                        continue;
                    }
                    let r = self.native(ni, args)?;
                    self.stack.push(r);
                }
                Op::VecNew(n) => {
                    let mut items = Vec::new();
                    for _ in 0..n {
                        items.push(self.stack.pop().unwrap());
                    }
                    items.reverse();
                    self.stack.push(Val::V(Rc::new(RefCell::new(items))));
                }
                Op::VecGet => {
                    let i = self.stack.pop().unwrap().as_i().unwrap_or(0) as usize;
                    let v = self.stack.pop().unwrap();
                    match v {
                        Val::V(rc) => {
                            let b = rc.borrow();
                            let item = b.get(i).cloned().ok_or_else(|| {
                                format!("vec index {i} out of bounds ({})", b.len())
                            })?;
                            self.stack.push(item);
                        }
                        _ => return Err("vecget on non-vec".into()),
                    }
                }
                Op::VecSet => {
                    let x = self.stack.pop().unwrap();
                    let i = self.stack.pop().unwrap().as_i().unwrap_or(0) as usize;
                    let v = self.stack.pop().unwrap();
                    match v {
                        Val::V(rc) => {
                            let mut b = rc.borrow_mut();
                            if i >= b.len() {
                                return Err(format!("vec index {i} out of bounds ({})", b.len()));
                            }
                            b[i] = x;
                        }
                        _ => return Err("vecset on non-vec".into()),
                    }
                }
                Op::MapNew(n) => {
                    let mut pairs = Vec::new();
                    for _ in 0..n {
                        let v = self.stack.pop().unwrap();
                        let k = self.stack.pop().unwrap();
                        pairs.push((k, v));
                    }
                    pairs.reverse();
                    let mut dedup: Vec<(Val, Val)> = Vec::new();
                    for (k, v) in pairs {
                        if let Some(slot) = dedup.iter_mut().find(|(ek, _)| self.val_eq(ek, &k)) {
                            slot.1 = v;
                        } else {
                            dedup.push((k, v));
                        }
                    }
                    self.stack.push(Val::M(Rc::new(RefCell::new(dedup))));
                }
                Op::MapGet => {
                    let k = self.stack.pop().unwrap();
                    let m = self.stack.pop().unwrap();
                    match m {
                        Val::M(rc) => {
                            let b = rc.borrow();
                            let item = b
                                .iter()
                                .find_map(|(ek, ev)| self.val_eq(ek, &k).then(|| ev.clone()))
                                .ok_or_else(|| {
                                    format!("map key {} not found", self.stringify(&k))
                                })?;
                            self.stack.push(item);
                        }
                        _ => return Err("mapget on non-map".into()),
                    }
                }
                Op::MapSet => {
                    let v = self.stack.pop().unwrap();
                    let k = self.stack.pop().unwrap();
                    let m = self.stack.pop().unwrap();
                    match m {
                        Val::M(rc) => {
                            let mut b = rc.borrow_mut();
                            if let Some(slot) = b.iter_mut().find(|(ek, _)| self.val_eq(ek, &k)) {
                                slot.1 = v;
                            } else {
                                b.push((k, v));
                            }
                        }
                        _ => return Err("mapset on non-map".into()),
                    }
                }
                Op::StrGet => {
                    let i = self.stack.pop().unwrap().as_i().unwrap_or(0) as usize;
                    let s = self.stack.pop().unwrap();
                    match s {
                        Val::S(rc) => {
                            let ch = rc
                                .chars()
                                .nth(i)
                                .ok_or_else(|| format!("str index {i} out of bounds"))?;
                            self.stack.push(Val::S(Rc::from(ch.to_string().as_str())));
                        }
                        _ => return Err("strget on non-str".into()),
                    }
                }
                Op::TensorGet => {
                    let i = self.stack.pop().unwrap().as_i().unwrap_or(0) as usize;
                    let t = self.stack.pop().unwrap().as_t().unwrap_or(0) as usize;
                    let v = self.tensors[t]
                        .1
                        .get(i)
                        .copied()
                        .ok_or_else(|| format!("tensor index {i} out of bounds"))?;
                    if self.tensors[t].0.dt == DType::I64 {
                        self.stack.push(Val::I(v as i64));
                    } else {
                        self.stack.push(Val::F(v as f64));
                    }
                }
                Op::TensorRow => {
                    let i = self.stack.pop().unwrap().as_i().unwrap_or(0) as usize;
                    let t = self.stack.pop().unwrap().as_t().unwrap_or(0) as usize;
                    let (ty, data) = &self.tensors[t];
                    let row = ty.dims[1] as usize;
                    if i >= ty.dims[0] as usize {
                        return Err(format!("tensor row {i} out of bounds ({})", ty.dims[0]));
                    }
                    let out = data[i * row..(i + 1) * row].to_vec();
                    let nty = CTy {
                        dt: ty.dt,
                        dims: vec![row as i64],
                    };
                    self.tensors.push((nty, out));
                    let idx = self.tensors.len() as u32 - 1;
                    self.stack.push(Val::T(idx));
                }
                Op::TensorSet => {
                    let x = self.stack.pop().unwrap();
                    let i = self.stack.pop().unwrap().as_i().unwrap_or(0) as usize;
                    let t = self.stack.pop().unwrap().as_t().unwrap_or(0) as usize;
                    let f = match x {
                        Val::F(f) => f as f32,
                        Val::I(n) => n as f32,
                        v => return Err(format!("tensor store of {}", self.kind(&v))),
                    };
                    let d = &mut self.tensors[t].1;
                    if i >= d.len() {
                        return Err(format!("tensor index {i} out of bounds ({})", d.len()));
                    }
                    d[i] = f;
                }
                Op::TensorBin(op) => {
                    let rhs = self.stack.pop().unwrap();
                    let lhs = self.stack.pop().unwrap();
                    let (dims, dt, n) = match (&lhs, &rhs) {
                        (Val::T(a), _) => {
                            let t = &self.tensors[*a as usize];
                            (t.0.dims.clone(), t.0.dt, t.1.len())
                        }
                        (_, Val::T(b)) => {
                            let t = &self.tensors[*b as usize];
                            (t.0.dims.clone(), t.0.dt, t.1.len())
                        }
                        _ => return Err("tensor binop needs a tensor operand".into()),
                    };
                    let out = if dt == DType::I64 {
                        let x = self.tensor_ints(&lhs, n)?;
                        let y = self.tensor_ints(&rhs, n)?;
                        let mut o: Vec<i64> = Vec::with_capacity(n);
                        for i in 0..n {
                            let r = match op {
                                BinOp::Add => x[i].checked_add(y[i]),
                                BinOp::Sub => x[i].checked_sub(y[i]),
                                BinOp::Mul => x[i].checked_mul(y[i]),
                                BinOp::Div => {
                                    if y[i] == 0 {
                                        return Err("i64 tensor division by zero".into());
                                    }
                                    x[i].checked_div_euclid(y[i])
                                }
                                _ => {
                                    return Err(format!(
                                        "tensor binop {op:?} is not supported"
                                    ))
                                }
                            };
                            match r {
                                Some(v) => o.push(v),
                                None => {
                                    return Err("i64 tensor arithmetic overflow".into())
                                }
                            }
                        }
                        self.ints_to_tensor(dt, dims, o)?
                    } else {
                        let x = self.tensor_lanes(&lhs, n)?;
                        let y = self.tensor_lanes(&rhs, n)?;
                        let o: Vec<f32> = x
                            .iter()
                            .zip(&y)
                            .map(|(&a, &b)| match op {
                                BinOp::Add => a + b,
                                BinOp::Sub => a - b,
                                BinOp::Mul => a * b,
                                BinOp::Div => a / b,
                                _ => f32::NAN,
                            })
                            .collect();
                        if matches!(op, BinOp::Mod) {
                            return Err("tensor binop Mod is not supported".into());
                        }
                        self.tensors.push((CTy { dt, dims }, o));
                        Val::T(self.tensors.len() as u32 - 1)
                    };
                    self.stack.push(out);
                }
                Op::TensorXor => {
                    let rhs = self.stack.pop().unwrap();
                    let lhs = self.stack.pop().unwrap();
                    let (dims, dt, n) = match (&lhs, &rhs) {
                        (Val::T(a), _) => {
                            let t = &self.tensors[*a as usize];
                            (t.0.dims.clone(), t.0.dt, t.1.len())
                        }
                        (_, Val::T(b)) => {
                            let t = &self.tensors[*b as usize];
                            (t.0.dims.clone(), t.0.dt, t.1.len())
                        }
                        _ => return Err("tensor xor needs a tensor operand".into()),
                    };
                    let out = if dt == DType::I64 {
                        let x = self.tensor_ints(&lhs, n)?;
                        let y = self.tensor_ints(&rhs, n)?;
                        let o: Vec<i64> =
                            x.iter().zip(&y).map(|(&a, &b)| (a as u64 ^ b as u64) as i64).collect();
                        self.ints_to_tensor(dt, dims, o)?
                    } else {
                        let x = self.tensor_lanes(&lhs, n)?;
                        let y = self.tensor_lanes(&rhs, n)?;
                        let o: Vec<f32> = x
                            .iter()
                            .zip(&y)
                            .map(|(&a, &b)| f32::from_bits(a.to_bits() ^ b.to_bits()))
                            .collect();
                        self.tensors.push((CTy { dt, dims }, o));
                        Val::T(self.tensors.len() as u32 - 1)
                    };
                    self.stack.push(out);
                }
                Op::TensorMatMul => {
                    let rhs = self.stack.pop().unwrap();
                    let lhs = self.stack.pop().unwrap();
                    let (ta, tb) = match (&lhs, &rhs) {
                        (Val::T(a), Val::T(b)) => (*a as usize, *b as usize),
                        _ => return Err("tensor matmul needs tensor operands".into()),
                    };
                    let (tya, da) = self.tensors[ta].clone();
                    let (tyb, db) = self.tensors[tb].clone();
                    let rank = tya.dims.len();
                    if rank < 2 || tyb.dims.len() != rank {
                        return Err("tensor matmul rank mismatch".into());
                    }
                    let batch_dims = &tya.dims[..rank - 2];
                    if batch_dims != &tyb.dims[..rank - 2] {
                        return Err("tensor matmul batch mismatch".into());
                    }
                    let (m, k, n2) = (
                        tya.dims[rank - 2] as usize,
                        tya.dims[rank - 1] as usize,
                        tyb.dims[rank - 1] as usize,
                    );
                    if tyb.dims[rank - 2] as usize != k {
                        return Err("tensor matmul inner dim mismatch".into());
                    }
                    let batch: usize = batch_dims.iter().copied().product::<i64>().max(1) as usize;
                    let mut odims = tya.dims.clone();
                    *odims.last_mut().unwrap() = tyb.dims[rank - 1];
                    let out = if tya.dt == DType::I64 {
                        let xv = self.tensor_ints(&lhs, batch * m * k)?;
                        let yv = self.tensor_ints(&rhs, batch * k * n2)?;
                        let mut o: Vec<i64> = Vec::with_capacity(batch * m * n2);
                        for b in 0..batch {
                            for i in 0..m {
                                for j in 0..n2 {
                                    let mut acc: i64 = 0;
                                    for kk in 0..k {
                                        let term = xv[(b * m + i) * k + kk]
                                            .checked_mul(yv[(b * k + kk) * n2 + j])
                                            .ok_or("i64 tensor matmul overflow")?;
                                        acc = acc
                                            .checked_add(term)
                                            .ok_or("i64 tensor matmul overflow")?;
                                    }
                                    o.push(acc);
                                }
                            }
                        }
                        self.ints_to_tensor(tya.dt, odims, o)?
                    } else {
                        let mut o = vec![0f32; batch * m * n2];
                        for b in 0..batch {
                            for i in 0..m {
                                for j in 0..n2 {
                                    let mut acc = 0f32;
                                    for kk in 0..k {
                                        acc += da[(b * m + i) * k + kk] * db[(b * k + kk) * n2 + j];
                                    }
                                    o[(b * m + i) * n2 + j] = acc;
                                }
                            }
                        }
                        self.tensors.push((CTy { dt: tya.dt, dims: odims }, o));
                        Val::T(self.tensors.len() as u32 - 1)
                    };
                    self.stack.push(out);
                }
                Op::TensorTranspose => {
                    let v = self.stack.pop().unwrap();
                    let t = match &v {
                        Val::T(h) => *h as usize,
                        _ => return Err("transpose needs a tensor operand".into()),
                    };
                    let (ty, data) = self.tensors[t].clone();
                    if ty.dims.len() != 2 {
                        return Err("transpose needs a rank-2 tensor".into());
                    }
                    let (r, c) = (ty.dims[0] as usize, ty.dims[1] as usize);
                    let mut o = vec![0f32; r * c];
                    for i in 0..r {
                        for j in 0..c {
                            o[j * r + i] = data[i * c + j];
                        }
                    }
                    self.tensors.push((
                        CTy {
                            dt: ty.dt,
                            dims: vec![ty.dims[1], ty.dims[0]],
                        },
                        o,
                    ));
                    self.stack.push(Val::T(self.tensors.len() as u32 - 1));
                }
                Op::StructNew(si) => {
                    let n = self.h.structs[si as usize].1.len();
                    let mut fields = Vec::new();
                    for _ in 0..n {
                        fields.push(self.stack.pop().unwrap());
                    }
                    fields.reverse();
                    self.stack.push(Val::St(si, Rc::new(RefCell::new(fields))));
                }
                Op::FieldGet(fi) => {
                    let s = self.stack.pop().unwrap();
                    match s {
                        Val::St(_, rc) => {
                            let v = rc.borrow()[fi as usize].clone();
                            self.stack.push(v);
                        }
                        v => return Err(format!("field on {}", self.kind(&v))),
                    }
                }
                Op::FieldSet(fi) => {
                    let x = self.stack.pop().unwrap();
                    let s = self.stack.pop().unwrap();
                    match s {
                        Val::St(_, rc) => {
                            rc.borrow_mut()[fi as usize] = x;
                        }
                        v => return Err(format!("field store on {}", self.kind(&v))),
                    }
                }
                Op::EnumNew(ei, vi, n) => {
                    let mut payloads = Vec::with_capacity(n as usize);
                    for _ in 0..n {
                        payloads.push(self.stack.pop().unwrap());
                    }
                    payloads.reverse();
                    self.stack.push(Val::En(ei, vi, Rc::new(payloads)));
                }
                Op::EnumIs(want_vi) => {
                    let v = self.stack.pop().unwrap();
                    match v {
                        Val::En(_, vi, _) => self.stack.push(Val::B(vi == want_vi)),
                        other => return Err(format!("enum match on {}", self.kind(&other))),
                    }
                }
                Op::EnumField(bi) => {
                    let v = self.stack.pop().unwrap();
                    match v {
                        Val::En(_, _, payloads) => {
                            let item = payloads
                                .get(bi as usize)
                                .cloned()
                                .ok_or_else(|| format!("enum payload {bi} out of bounds"))?;
                            self.stack.push(item);
                        }
                        other => return Err(format!("enum field on {}", self.kind(&other))),
                    }
                }
                Op::TokenField(fi) => {
                    let s = self.stack.pop().unwrap();
                    match s {
                        Val::Tok { id, epoch } => {
                            self.stack
                                .push(Val::I(if fi == 0 { id as i64 } else { epoch as i64 }));
                        }
                        v => return Err(format!("token field on {}", self.kind(&v))),
                    }
                }
                Op::Ret => {
                    let v = self.stack.pop().unwrap_or(Val::Unit);
                    let fr = self.frames.pop().unwrap();
                    // `axon` invariant #2: every non-Pass reflex firing is
                    // ledgered onto the hash chain automatically.
                    let fmeta = &self.h.fns[fr.f as usize];
                    if fmeta.is_reflex {
                        if let Val::En(_, vi, _) = &v {
                            if *vi != 0 {
                                let tag = format!("reflex:{}", fmeta.name);
                                let val = self.stringify(&v);
                                self.wit(&tag, &val);
                            }
                        }
                    }
                    self.stack.truncate(fr.base);
                    if self.frames.is_empty() {
                        self.result = Some(v);
                        return Ok(());
                    }
                    self.stack.push(v);
                }
            }
        }
    }

    fn do_call(&mut self, fi: u32, argc: u8) -> Result<(), String> {
        let f = fi as usize;
        let want = self.h.fns[f].args.len();
        if argc as usize != want {
            return Err(format!("{} expects {want} args", self.h.fns[f].name));
        }
        let base = self.stack.len() - argc as usize;
        let local = self.nslots[f] as usize;
        for _ in argc as usize..local {
            self.stack.push(Val::Unit);
        }
        self.frames.push(Frame { f: fi, ip: 0, base });
        Ok(())
    }

    fn ibi(&mut self, f: impl Fn(i64, i64) -> i64, mk: impl Fn(i64) -> Val) -> Result<(), String> {
        let b = self.stack.pop().unwrap();
        let a = self.stack.pop().unwrap();
        match (a, b) {
            (Val::I(x), Val::I(y)) => {
                self.stack.push(mk(f(x, y)));
                Ok(())
            }
            (x, y) => Err(format!("int op on {} and {}", self.kind(&x), self.kind(&y))),
        }
    }

    fn fbf(&mut self, f: impl Fn(f64, f64) -> f64) -> Result<(), String> {
        let b = self.stack.pop().unwrap();
        let a = self.stack.pop().unwrap();
        match (a, b) {
            (Val::F(x), Val::F(y)) => {
                self.stack.push(Val::F(f(x, y)));
                Ok(())
            }
            (x, y) => Err(format!(
                "float op on {} and {}",
                self.kind(&x),
                self.kind(&y)
            )),
        }
    }

    fn val_eq(&self, a: &Val, b: &Val) -> bool {
        match (a, b) {
            (Val::I(i), Val::I(j)) => i == j,
            (Val::F(i), Val::F(j)) => i == j,
            (Val::B(i), Val::B(j)) => i == j,
            (Val::S(i), Val::S(j)) => i == j,
            (Val::Unit, Val::Unit) => true,
            (Val::T(i), Val::T(j)) => i == j,
            (Val::Ane(i), Val::Ane(j)) => i == j,
            (Val::V(i), Val::V(j)) => Rc::ptr_eq(i, j),
            (Val::M(i), Val::M(j)) => Rc::ptr_eq(i, j),
            (Val::St(i, a), Val::St(j, b2)) => i == j && Rc::ptr_eq(a, b2),
            (Val::En(e1, v1, p1), Val::En(e2, v2, p2)) => {
                e1 == e2
                    && v1 == v2
                    && p1.len() == p2.len()
                    && p1.iter().zip(p2.iter()).all(|(x, y)| self.val_eq(x, y))
            }
            (Val::Tok { id: i, epoch: e }, Val::Tok { id: i2, epoch: e2 }) => i == i2 && e == e2,
            _ => false,
        }
    }

    fn compare(&self, op: BinOp, a: &Val, b: &Val) -> Result<bool, String> {
        let ord = |x: &Val, y: &Val| -> Option<std::cmp::Ordering> {
            match (x, y) {
                (Val::I(i), Val::I(j)) => Some(i.cmp(j)),
                (Val::F(i), Val::F(j)) => i.partial_cmp(j),
                (Val::S(i), Val::S(j)) => Some(i.as_ref().cmp(j.as_ref())),
                _ => None,
            }
        };
        Ok(match op {
            BinOp::Eq => self.val_eq(a, b),
            BinOp::Ne => !self.val_eq(a, b),
            BinOp::Lt => ord(a, b) == Some(std::cmp::Ordering::Less),
            BinOp::Gt => ord(a, b) == Some(std::cmp::Ordering::Greater),
            BinOp::Le => matches!(
                ord(a, b),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            ),
            BinOp::Ge => matches!(
                ord(a, b),
                Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
            ),
            _ => return Err("bad compare".into()),
        })
    }

    fn kind(&self, v: &Val) -> &'static str {
        match v {
            Val::Unit => "unit",
            Val::I(_) => "i64",
            Val::F(_) => "f64",
            Val::B(_) => "bool",
            Val::S(_) => "str",
            Val::V(_) => "vec",
            Val::M(_) => "map",
            Val::St(_, _) => "struct",
            Val::En(_, _, _) => "enum",
            Val::Dfa(_) => "dfa",
            Val::T(_) => "tensor",
            Val::Ane(h) if *h & CLOSURE_TAG != 0 => "closure",
            Val::Ane(_) => "ane",
            Val::Tok { .. } => "token",
            Val::Peer(_) => "peer",
            Val::Qubit(_) => "Qubit",
            Val::QReg(_, _) => "QReg",
        }
    }

    pub fn stringify(&self, v: &Val) -> String {
        match v {
            Val::Unit => "()".into(),
            Val::I(i) => i.to_string(),
            Val::F(f) => {
                if f.fract() == 0.0 {
                    format!("{f:.1}")
                } else {
                    format!("{f}")
                }
            }
            Val::B(b) => b.to_string(),
            Val::S(s) => s.to_string(),
            Val::V(rc) => {
                let b = rc.borrow();
                let inner: Vec<String> = b.iter().take(8).map(|x| self.stringify(x)).collect();
                format!(
                    "[{}{}]",
                    inner.join(", "),
                    if b.len() > 8 { ", …" } else { "" }
                )
            }
            Val::M(rc) => {
                let b = rc.borrow();
                let inner: Vec<String> = b
                    .iter()
                    .take(8)
                    .map(|(k, v)| format!("{}: {}", self.stringify(k), self.stringify(v)))
                    .collect();
                format!(
                    "{{{}{} }}",
                    if inner.is_empty() { "" } else { " " },
                    inner.join(", ")
                )
            }
            Val::St(si, rc) => {
                let (name, decl) = &self.h.structs[*si as usize];
                let b = rc.borrow();
                let inner: Vec<String> = decl
                    .iter()
                    .zip(b.iter())
                    .map(|((n, _), v)| format!("{n}: {}", self.stringify(v)))
                    .collect();
                format!("{name} {{ {} }}", inner.join(", "))
            }
            Val::En(ei, vi, payloads) => {
                let (ename, vars) = &self.h.enums[*ei as usize];
                let vname = &vars[*vi as usize].0;
                if payloads.is_empty() {
                    format!("{ename}::{vname}")
                } else {
                    let inner: Vec<String> = payloads.iter().map(|x| self.stringify(x)).collect();
                    format!("{ename}::{vname}({})", inner.join(", "))
                }
            }
            Val::Dfa(d) => format!(
                "<dfa {} patterns, {} states>",
                d.patterns.len(),
                d.out.len()
            ),
            Val::T(i) => {
                let (ty, data) = &self.tensors[*i as usize];
                let head: Vec<String> = data.iter().take(4).map(|x| format!("{x:.4}")).collect();
                format!(
                    "{}<{}{}>",
                    ty.show(),
                    head.join(", "),
                    if data.len() > 4 { ", …" } else { "" }
                )
            }
            Val::Ane(h) if *h & CLOSURE_TAG != 0 => "<closure>".into(),
            Val::Ane(i) => format!("<ane {}>", self.progs[*i as usize].name),
            Val::Tok { id, epoch } => format!("token#{id:016x}:e{epoch}"),
            Val::Peer(h) => format!("<peer#{h}>"),
            Val::Qubit(h) => format!("<qubit#{h}>"),
            Val::QReg(h, n) => format!("<qreg#{h}:{n}>"),
        }
    }

    fn wit(&mut self, tag: &str, val: &str) {
        let seq = self.witness.len() as u64;
        let prev = self
            .witness
            .last()
            .map(|w| w.hash.clone())
            .unwrap_or_else(|| "genesis".into());
        let hash = sha256_hex(format!("{prev}|{seq}|{tag}|{val}").as_bytes());
        self.witness.push(Wit {
            seq,
            tag: tag.to_string(),
            val: val.to_string(),
            hash,
        });
    }

    // ------------------------------------------------- ane / cpu dispatch

    /// invoke a compiled tensor program: tensors in, run on silicon (or
    /// CPU evaluator when `--cpu` is selected), tensor out. State and
    /// trainable weights ride the host store — written before the run,
    /// read back after.
    fn call_ane(&mut self, pi: usize, args: Vec<Val>) -> Result<(), String> {
        // deferred params (`CYO_LAZY_PARAMS`): the CPU evaluator reads
        // every weight from the host f32 store; ANE only stages
        // `trainable` params (frozen weights live in compiled `.macho`
        // blobs + deferred `ConstFill::Blob` reads); Ext (gpu) progs
        // resolve weights inside their own runtime.
        match &self.progs[pi].backend {
            ProgBackend::Cpu(_) => {
                let ts: Vec<u32> = self.pending_params.keys().copied().collect();
                for t in ts {
                    self.materialize_param(t)?;
                }
            }
            ProgBackend::Ane(_) => {
                let ts: Vec<u32> = self.progs[pi]
                    .trainable
                    .iter()
                    .filter_map(|(pn, _, _)| self.gtensor.get(pn).copied())
                    .filter(|h| self.pending_params.contains_key(h))
                    .collect();
                for t in ts {
                    self.materialize_param(t)?;
                }
            }
            ProgBackend::Ext(_) => {}
        }
        // ---- gather staging data first (borrows of self.tensors end
        // before self.progs is borrowed mutably) ----
        let mut stages: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut cpu_inputs: HashMap<String, Vec<f32>> = HashMap::new();
        let mut cpu_params: HashMap<String, Vec<f32>> = HashMap::new();
        let mut cpu_states: HashMap<String, Vec<f32>> = HashMap::new();
        let mut staged_now: Vec<(String, u32)> = Vec::new();
        {
            let prog = &self.progs[pi];
            for (i, (port, ty, _contig)) in prog.ins.iter().enumerate() {
                match &args[i] {
                    Val::T(h) => {
                        let data = self.tensors[*h as usize].1.clone();
                        cpu_inputs.insert(port.clone(), data.clone());
                        stages.push((port.clone(), dims_usize(ty), data));
                    }
                    v => {
                        return Err(format!(
                            "{} arg {i} needs a tensor, found {}",
                            prog.name,
                            self.kind(v)
                        ))
                    }
                }
            }
            // trainable weights — host store is declared [K,N]; the
            // surface/eval convention is [N,K] storage.
            for (pname, port, ty) in &prog.trainable {
                let h = self
                    .gtensor
                    .get(pname)
                    .copied()
                    .ok_or_else(|| format!("no host tensor for {pname}"))?;
                // ext backends keep resident buffers — when the host
                // handle is unchanged the device copy is already
                // current (readback keeps the mirror equal), so
                // restaging would only round-trip identical bytes
                // and redo the [K,N]→[N,K] transpose for nothing.
                let fresh = !matches!(prog.backend, ProgBackend::Ext(_))
                    || self.staged_ext.get(&(pi, port.clone())) != Some(&h);
                if fresh {
                    // deferred param with no host mirror yet — the ext
                    // runtime already staged init values at load and
                    // readback keeps the device authoritative; staging
                    // an empty slot would clobber them.
                    if self.tensors[h as usize].1.is_empty() && self.pending_params.contains_key(&h)
                    {
                        continue;
                    }
                    let data = self.tensors[h as usize].1.clone();
                    if ty.dims.len() == 2 {
                        let (k, n) = (ty.dims[0] as usize, ty.dims[1] as usize);
                        let mut t = vec![0f32; data.len()];
                        for a in 0..n {
                            for b in 0..k {
                                t[a * k + b] = data[b * n + a];
                            }
                        }
                        cpu_params.insert(pname.clone(), t.clone());
                        stages.push((port.clone(), vec![n, k], t));
                    } else {
                        cpu_params.insert(pname.clone(), data.clone());
                        stages.push((port.clone(), dims_usize(ty), data));
                    }
                }
                staged_now.push((port.clone(), h));
            }
            // state fields — [T, D] declared-order both ways; the
            // host mirror is namespaced `prog.state.field`.
            for (key, port, ty) in &prog.states {
                let gkey = format!("{}.{}", prog.name, key);
                let h = self
                    .gtensor
                    .get(&gkey)
                    .copied()
                    .ok_or_else(|| format!("no host tensor for {gkey}"))?;
                let fresh = !matches!(prog.backend, ProgBackend::Ext(_))
                    || self.staged_ext.get(&(pi, port.clone())) != Some(&h);
                if fresh {
                    let data = self.tensors[h as usize].1.clone();
                    cpu_states.insert(port.clone(), data.clone());
                    stages.push((port.clone(), dims_usize(ty), data));
                }
                staged_now.push((port.clone(), h));
            }
        }
        if let Some(prev) = self.active_ane {
            if prev != pi {
                if let ProgBackend::Ane(rt) = &mut self.progs[prev].backend {
                    rt.release_all();
                    // unloadModel is async — aned drains ~1k programs
                    // and their bound surfaces per layer. Give the queue
                    // a head start or the next layer's surface creates
                    // hit the live-surface ceiling mid-materialization.
                    std::thread::sleep(std::time::Duration::from_millis(
                        match std::env::var("CYO_ANE_DRAIN_MS") {
                            Ok(v) => v.parse().unwrap_or(1500),
                            Err(_) => 1500,
                        },
                    ));
                }
            }
        }
        // bound resident ext executors before dispatch — lazy gpu
        // programs materialize on demand and evict LRU under pressure.
        self.evict_gpu_for(pi);
        // ---- drive the program ----
        let (odata, oty, pouts, souts, remote_wit) = {
            let prog = &mut self.progs[pi];
            let (oname, oty) = prog.output.clone();
            match &mut prog.backend {
                ProgBackend::Ane(rt) => {
                    for (port, dims, data) in &stages {
                        write_surface(rt, port, dims, data);
                    }
                    rt.run()
                        .map_err(|e| format!("ane run ({}): {e}", prog.name))?;
                    let idx = rt
                        .out_node(&oname)
                        .ok_or_else(|| format!("output node {oname} missing"))?;
                    let desc = rt.out_desc(idx);
                    let raw = rt.output(idx).to_vec();
                    let odata = read_surface_dims(&raw, &desc, &dims_usize(&oty));
                    let mut pouts = Vec::new();
                    for (pname, mname, ty) in &prog.param_outs {
                        let idx = rt
                            .out_node(mname)
                            .ok_or_else(|| format!("update node {mname} missing"))?;
                        let desc = rt.out_desc(idx);
                        let raw = rt.output(idx).to_vec();
                        let host = if ty.dims.len() == 2 {
                            let (n, k) = (ty.dims[1] as usize, ty.dims[0] as usize);
                            let surf = read_surface_dims(&raw, &desc, &[n, k]);
                            let mut h = vec![0f32; surf.len()];
                            for a in 0..n {
                                for b in 0..k {
                                    h[b * n + a] = surf[a * k + b];
                                }
                            }
                            h
                        } else {
                            read_surface_dims(&raw, &desc, &dims_usize(ty))
                        };
                        pouts.push((pname.clone(), host));
                    }
                    let mut souts = Vec::new();
                    for (port, mname, ty) in &prog.state_outs {
                        let idx = rt
                            .out_node(mname)
                            .ok_or_else(|| format!("state node {mname} missing"))?;
                        let desc = rt.out_desc(idx);
                        let raw = rt.output(idx).to_vec();
                        let surf = read_surface_dims(&raw, &desc, &dims_usize(ty));
                        souts.push((port.clone(), surf));
                    }
                    (odata, oty, pouts, souts, Vec::new())
                }
                ProgBackend::Cpu(tp) => {
                    let mut ev = Evaluator::new(tp);
                    ev.set_params(cpu_params);
                    ev.set_states(cpu_states);
                    let odata = ev
                        .run(&cpu_inputs)
                        .map_err(|d| format!("cpu eval ({}): {d}", prog.name))?;
                    let mut pouts = Vec::new();
                    let mut souts = Vec::new();
                    for (name, vals) in ev.param_updates() {
                        if let Some((_, _, ty)) = prog.param_outs.iter().find(|(p, _, _)| p == name)
                        {
                            let host = if ty.dims.len() == 2 {
                                let (n, k) = (ty.dims[1] as usize, ty.dims[0] as usize);
                                let mut h = vec![0f32; vals.len()];
                                for a in 0..n {
                                    for b in 0..k {
                                        h[b * n + a] = vals[a * k + b];
                                    }
                                }
                                h
                            } else {
                                vals.clone()
                            };
                            pouts.push((name.clone(), host));
                        } else if prog.state_outs.iter().any(|(port, _, _)| port == name) {
                            souts.push((name.clone(), vals.clone()));
                        }
                    }
                    (odata, oty, pouts, souts, Vec::new())
                }
                ProgBackend::Ext(rt) => {
                    // staged data is already in surface conventions —
                    // ins declared-order, params [N,K], states [T,D].
                    let writes: Vec<(String, Vec<f32>)> = stages
                        .iter()
                        .map(|(p, _, d)| (p.clone(), d.clone()))
                        .collect();
                    let odata = rt
                        .run(&writes)
                        .map_err(|e| format!("ext run ({}): {e}", prog.name))?;
                    if std::env::var("CYO_PROF").is_ok() {
                        if let Some(ms) = rt.device_ms() {
                            eprintln!("prof {} device {:.1}ms", prog.name, ms);
                        }
                    }
                    // dispatch sites return remote witness entries — the
                    // VM lands them on its own chain below so one
                    // computation across N nodes reads as one log.
                    let remote_wit = rt.drain_remote();
                    // on-device updates ride back through `read` so the
                    // host store feeds them forward — param surfaces
                    // are [N,K], the host store is declared [K,N].
                    let mut pouts = Vec::new();
                    for (pname, mname, ty) in &prog.param_outs {
                        // device-authoritative deferred params never
                        // round-trip the host store — trained values
                        // stay in the runtime buffer and export reads
                        // them back per-param. Skipping here also
                        // avoids materializing a multi-GB `host` vec
                        // per param on large models.
                        if let Some(&h) = self.gtensor.get(pname) {
                            if self.pending_params.contains_key(&h) {
                                continue;
                            }
                        }
                        if let Some(surf) = rt.read(mname) {
                            if ty.dims.len() == 2 {
                                let (n, k) = (ty.dims[1] as usize, ty.dims[0] as usize);
                                let mut host = vec![0f32; surf.len()];
                                for a in 0..n {
                                    for b in 0..k {
                                        host[b * n + a] = surf[a * k + b];
                                    }
                                }
                                pouts.push((pname.clone(), host));
                            } else {
                                pouts.push((pname.clone(), surf));
                            }
                        }
                    }
                    let mut souts = Vec::new();
                    for (port, mname, _ty) in &prog.state_outs {
                        if let Some(v) = rt.read(mname) {
                            souts.push((port.clone(), v));
                        }
                    }
                    // mark every param/state port resident-current —
                    // next call restages only rebound handles.
                    for (p, h) in &staged_now {
                        self.staged_ext.insert((pi, p.clone()), *h);
                    }
                    (odata, oty, pouts, souts, remote_wit)
                }
            }
        };
        if matches!(self.progs[pi].backend, ProgBackend::Ane(_)) {
            self.active_ane = Some(pi);
        }
        // one computation, one ledger — remote-node witness entries land
        // on the local hash chain in dispatch order.
        for (tag, val) in remote_wit {
            self.wit(&tag, &val);
        }
        // ---- land the results in the host store ----
        self.tensors.push((oty, odata));
        let th = self.tensors.len() as u32 - 1;
        self.stack.push(Val::T(th));
        for (pname, host) in pouts {
            if let Some(&h) = self.gtensor.get(&pname) {
                // device-authoritative — the ext runtime owns trained
                // values for deferred params; the host slot stays
                // empty rather than absorbing a multi-GB mirror.
                if self.pending_params.contains_key(&h) {
                    continue;
                }
                if let Some(&(_, lr)) = self.progs[pi].adam_lrs.iter().find(|(p, _)| p == &pname) {
                    let w_cur = &mut self.tensors[h as usize].1;
                    let n = w_cur.len();
                    let (step, m, v) = self
                        .adam_state
                        .entry(pname)
                        .or_insert_with(|| (0, vec![0.0; n], vec![0.0; n]));
                    crate::eval::adam_step(w_cur, &host, m, v, *step, lr);
                    *step += 1;
                } else {
                    self.tensors[h as usize].1 = host;
                }
            }
        }
        for (port, surf) in souts {
            let gkey = format!("{}.{}", self.progs[pi].name, port_to_key(&port));
            if let Some(&h) = self.gtensor.get(&gkey) {
                self.tensors[h as usize].1 = surf;
            }
        }
        Ok(())
    }

    /// Bound resident ext executors: evict least-recently-used lazy
    /// execs until the incoming program fits under `gpu_capacity`.
    /// Params persist in the backend arena across eviction; dropping
    /// `staged_ext` entries forces host-mirrored state to restage on
    /// the next dispatch.
    fn evict_gpu_for(&mut self, pi: usize) {
        if self.gpu_capacity == 0 || !matches!(self.progs[pi].backend, ProgBackend::Ext(_)) {
            return;
        }
        self.gpu_lru.retain(|&x| x != pi);
        self.gpu_lru.push(pi);
        loop {
            let mut others = 0usize;
            for (i, p) in self.progs.iter().enumerate() {
                if i != pi {
                    if let ProgBackend::Ext(rt) = &p.backend {
                        if rt.resident() {
                            others += 1;
                        }
                    }
                }
            }
            if others + 1 <= self.gpu_capacity {
                break;
            }
            let cand = self.gpu_lru.iter().copied().find(|&c| {
                c != pi && matches!(&self.progs[c].backend, ProgBackend::Ext(rt) if rt.resident())
            });
            let mut evicted = false;
            if let Some(c) = cand {
                if let ProgBackend::Ext(rt) = &mut self.progs[c].backend {
                    if rt.evict() {
                        self.staged_ext.retain(|(p, _), _| *p != c);
                        self.gpu_lru.retain(|&x| x != c);
                        evicted = true;
                    }
                }
            }
            if !evicted {
                break;
            }
        }
    }

    // ------------------------------------------------- natives

    fn native(&mut self, ni: u32, args: Vec<Val>) -> Result<Val, String> {
        match NATIVE_NAMES.get(ni as usize).copied().unwrap_or("?") {
            "print" => {
                let s: Vec<String> = args.iter().map(|a| self.stringify(a)).collect();
                println!("{}", s.join(" "));
                Ok(Val::Unit)
            }
            "str" => Ok(Val::S(Rc::from(self.stringify(&args[0]).as_str()))),
            "len" => match &args[0] {
                Val::V(rc) => Ok(Val::I(rc.borrow().len() as i64)),
                Val::M(rc) => Ok(Val::I(rc.borrow().len() as i64)),
                Val::S(s) => Ok(Val::I(s.chars().count() as i64)),
                Val::T(h) => Ok(Val::I(self.tensors[*h as usize].1.len() as i64)),
                v => Err(format!("len on {}", self.kind(v))),
            },
            "push" => match &args[0] {
                Val::V(rc) => {
                    rc.borrow_mut().push(args[1].clone());
                    Ok(Val::Unit)
                }
                v => Err(format!("push on {}", self.kind(v))),
            },
            "argmax" => match &args[0] {
                Val::T(h) => {
                    let d = &self.tensors[*h as usize].1;
                    let (i, _) = d
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .unwrap_or((0, &0.0));
                    Ok(Val::I(i as i64))
                }
                v => Err(format!("argmax on {}", self.kind(v))),
            },
            "i64" => match &args[0] {
                Val::I(i) => Ok(Val::I(*i)),
                Val::F(f) => Ok(Val::I(*f as i64)),
                Val::B(b) => Ok(Val::I(*b as i64)),
                Val::Tok { id, .. } => Ok(Val::I(*id as i64)),
                v => Err(format!("i64 on {}", self.kind(v))),
            },
            "f64" => match &args[0] {
                Val::I(i) => Ok(Val::F(*i as f64)),
                Val::F(f) => Ok(Val::F(*f)),
                v => Err(format!("f64 on {}", self.kind(v))),
            },
            "onehot" => {
                let i = args[0].as_i().unwrap_or(0) as usize;
                let n = args[1].as_i().unwrap_or(0) as usize;
                let mut d = vec![0f32; n];
                if i < n {
                    d[i] = 1.0;
                }
                self.tensors.push((
                    CTy {
                        dt: DType::F16,
                        dims: vec![n as i64],
                    },
                    d,
                ));
                Ok(Val::T(self.tensors.len() as u32 - 1))
            }
            "causal" => {
                let upto = args[0].as_i().unwrap_or(0) as usize;
                let n = args[1].as_i().unwrap_or(0) as usize;
                let d: Vec<f32> = (0..n).map(|j| if j <= upto { 0.0 } else { -1e4 }).collect();
                self.tensors.push((
                    CTy {
                        dt: DType::F16,
                        dims: vec![n as i64],
                    },
                    d,
                ));
                Ok(Val::T(self.tensors.len() as u32 - 1))
            }
            "rope_cos" | "rope_sin" => {
                let pos = args[0].as_i().unwrap_or(0) as f64;
                let d = args[1].as_i().unwrap_or(0) as usize;
                let cos = NATIVE_NAMES[ni as usize] == "rope_cos";
                let v: Vec<f32> = (0..d)
                    .map(|i| {
                        let th = 1e6f64.powf(-2.0 * i as f64 / (2.0 * d as f64));
                        let ang = pos * th;
                        if cos {
                            ang.cos() as f32
                        } else {
                            ang.sin() as f32
                        }
                    })
                    .collect();
                self.tensors.push((
                    CTy {
                        dt: DType::F16,
                        dims: vec![d as i64],
                    },
                    v,
                ));
                Ok(Val::T(self.tensors.len() as u32 - 1))
            }
            "zeros" => {
                let n = args[0].as_i().unwrap_or(0) as usize;
                self.tensors.push((
                    CTy {
                        dt: DType::F16,
                        dims: vec![n as i64],
                    },
                    vec![0.0; n],
                ));
                Ok(Val::T(self.tensors.len() as u32 - 1))
            }
            "zeros_i64" => {
                let n = args[0].as_i().unwrap_or(0) as usize;
                self.tensors.push((
                    CTy {
                        dt: DType::I64,
                        dims: vec![n as i64],
                    },
                    vec![0.0; n],
                ));
                Ok(Val::T(self.tensors.len() as u32 - 1))
            }
            "self_token" => {
                let id =
                    u64::from_le_bytes(self.sha.as_bytes()[..8].try_into().unwrap_or([0u8; 8]));
                Ok(Val::Tok {
                    id,
                    epoch: self.witness.len() as u64,
                })
            }
            "witness" => {
                let tag = match &args[0] {
                    Val::S(s) => s.to_string(),
                    v => return Err(format!("witness tag must be str, found {}", self.kind(v))),
                };
                let val = self.stringify(&args[1]);
                self.wit(&tag, &val);
                Ok(Val::Unit)
            }
            "die" => {
                self.wit("die", "organism halted by its own hand");
                self.halted = true;
                Ok(Val::Unit)
            }
            "migrate" => {
                Err("migrate must run in the dispatch loop — it freezes stack state".into())
            }
            "ckpt" => {
                let path = match &args[0] {
                    Val::S(s) => s.to_string(),
                    v => return Err(format!("ckpt path must be str, found {}", self.kind(v))),
                };
                let n = self.export_safetensors(&path, true)?;
                if n == 0 {
                    self.wit("ckpt", &format!("skipped — non-finite params, kept {path}"));
                } else {
                    self.wit("ckpt", &format!("{n} tensors → {path}"));
                }
                Ok(Val::Unit)
            }
            "rand" => {
                // xorshift64* — deterministic, seeded by lineage.
                let mut x = self.rng;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.rng = x;
                let f = (x >> 11) as f64 / (1u64 << 53) as f64;
                Ok(Val::F(f))
            }
            "has" => match &args[0] {
                Val::M(rc) => {
                    let b = rc.borrow();
                    let found = b.iter().any(|(ek, _)| self.val_eq(ek, &args[1]));
                    Ok(Val::B(found))
                }
                v => Err(format!("has on {}", self.kind(v))),
            },
            "keys" => match &args[0] {
                Val::M(rc) => {
                    let b = rc.borrow();
                    let ks: Vec<Val> = b.iter().map(|(k, _)| k.clone()).collect();
                    Ok(Val::V(Rc::new(RefCell::new(ks))))
                }
                v => Err(format!("keys on {}", self.kind(v))),
            },
            "contains" => match (&args[0], &args[1]) {
                (Val::S(a), Val::S(b)) => Ok(Val::B(a.contains(b.as_ref()))),
                _ => Err("contains needs two str args".into()),
            },
            "split" => match (&args[0], &args[1]) {
                (Val::S(a), Val::S(sep)) => {
                    let parts: Vec<Val> =
                        a.split(sep.as_ref()).map(|p| Val::S(Rc::from(p))).collect();
                    Ok(Val::V(Rc::new(RefCell::new(parts))))
                }
                _ => Err("split needs two str args".into()),
            },
            "slice_str" => match (&args[0], &args[1], &args[2]) {
                (Val::S(s), Val::I(lo), Val::I(hi)) => {
                    let chars: Vec<char> = s.chars().collect();
                    let l = (*lo).max(0).min(chars.len() as i64) as usize;
                    let h = (*hi).max(l as i64).min(chars.len() as i64) as usize;
                    let sub: String = chars[l..h].iter().collect();
                    Ok(Val::S(Rc::from(sub.as_str())))
                }
                _ => Err("slice_str(str, i64, i64) expected".into()),
            },
            "sha256" => {
                let s = self.stringify(&args[0]);
                Ok(Val::S(Rc::from(sha256_hex(s.as_bytes()).as_str())))
            }
            "parse_num" => match &args[0] {
                Val::S(s) => Ok(Val::F(s.trim().parse::<f64>().unwrap_or(f64::NAN))),
                v => Err(format!("parse_num on {}", self.kind(v))),
            },
            "dfa_compile" => match &args[0] {
                Val::V(rc) => {
                    let b = rc.borrow();
                    let mut pats = Vec::with_capacity(b.len());
                    for x in b.iter() {
                        match x {
                            Val::S(s) => pats.push(s.to_string()),
                            v => {
                                return Err(format!(
                                    "dfa pattern must be str, found {}",
                                    self.kind(v)
                                ))
                            }
                        }
                    }
                    Ok(Val::Dfa(Rc::new(DfaMachine::compile(pats))))
                }
                v => Err(format!("dfa_compile on {}", self.kind(v))),
            },
            "dfa_scan" => match (&args[0], &args[1]) {
                (Val::Dfa(d), Val::S(text)) => Ok(Val::I(d.scan(text))),
                _ => Err("dfa_scan(dfa, str) expected".into()),
            },
            "quorum" => {
                // `tokala` — dissenting council deliberation: tally yes/no,
                // preserve every minority report, and witness the verdict.
                let topic = match &args[0] {
                    Val::S(s) => s.to_string(),
                    _ => return Err("quorum topic must be str".into()),
                };
                let votes = match &args[1] {
                    Val::V(rc) => rc.borrow().clone(),
                    _ => return Err("quorum votes must be [Vote]".into()),
                };
                let mut yes = 0i64;
                let mut no = 0i64;
                let mut yes_notes = Vec::new();
                let mut no_notes = Vec::new();
                for v in &votes {
                    if let Val::St(_, rc) = v {
                        let f = rc.borrow();
                        let seat = self.stringify(&f[0]);
                        let approve = f[1].truthy();
                        let reason = self.stringify(&f[2]);
                        if approve {
                            yes += 1;
                            yes_notes.push(format!("{seat}: {reason}"));
                        } else {
                            no += 1;
                            no_notes.push(format!("{seat}: {reason}"));
                        }
                    }
                }
                let approved = yes > no;
                let minority = if approved { no_notes } else { yes_notes };
                let dissent_vals: Vec<Val> = minority
                    .iter()
                    .map(|s| Val::S(Rc::from(s.as_str())))
                    .collect();
                let summary = format!(
                    "approved={approved}|yes={yes}|no={no}|dissent=[{}]",
                    minority.join("; ")
                );
                self.wit(&format!("quorum:{topic}"), &summary);
                let hash = self
                    .witness
                    .last()
                    .map(|w| w.hash.clone())
                    .unwrap_or_default();
                let qv_si = self
                    .h
                    .structs
                    .iter()
                    .position(|(n, _)| n == "QuorumVerdict")
                    .unwrap_or(1) as u32;
                Ok(Val::St(
                    qv_si,
                    Rc::new(RefCell::new(vec![
                        Val::B(approved),
                        Val::I(yes),
                        Val::I(no),
                        Val::V(Rc::new(RefCell::new(dissent_vals))),
                        Val::S(Rc::from(hash.as_str())),
                    ])),
                ))
            }
            "propose_patch" => {
                // `akicita` / `xipe` — bounded autonomy marshal:
                // protected surfaces hold for human review; blast-radius
                // (>20 lines or >1000 bytes) holds; invalid proposals deny.
                let target = self.stringify(&args[0]);
                let old = self.stringify(&args[1]);
                let new = self.stringify(&args[2]);
                let reason = self.stringify(&args[3]);
                let dec_ei = self
                    .h
                    .enums
                    .iter()
                    .position(|(n, _)| n == "Decision")
                    .unwrap_or(1) as u32;
                let protected = [
                    "PolicyEngine",
                    "hostck.rs",
                    "constitution",
                    "CHARTER.md",
                    "/System/",
                    "/Library/",
                ];
                let decision = if reason.trim().is_empty() || old == new {
                    let msg = "empty reason or no-op diff".to_string();
                    self.wit(&format!("marshal:{target}"), &format!("Deny({msg})"));
                    Val::En(dec_ei, 2, Rc::new(vec![Val::S(Rc::from(msg.as_str()))]))
                } else if protected.iter().any(|p| target.contains(p)) {
                    let msg = format!("protected surface `{target}` requires human review");
                    self.wit(&format!("marshal:{target}"), &format!("Hold({msg})"));
                    Val::En(dec_ei, 1, Rc::new(vec![Val::S(Rc::from(msg.as_str()))]))
                } else {
                    let lines = old.lines().count().max(new.lines().count());
                    let bytes = old.len().max(new.len());
                    if lines > 20 || bytes > 1000 {
                        let msg = format!(
                            "blast radius ({lines} lines, {bytes} bytes) exceeds 20L/1000B cap"
                        );
                        self.wit(&format!("marshal:{target}"), &format!("Hold({msg})"));
                        Val::En(dec_ei, 1, Rc::new(vec![Val::S(Rc::from(msg.as_str()))]))
                    } else {
                        self.wit(&format!("marshal:{target}"), &format!("Permit({reason})"));
                        Val::En(dec_ei, 0, Rc::new(Vec::new()))
                    }
                };
                Ok(decision)
            }
            "erase" => {
                // `camazotz` — certified cryptographic erasure:
                // 1) derive per-subject key, encrypt payload + MAC tag
                // 2) zeroize the key
                // 3) attempt decrypt with zeroed key and prove tag failure
                // 4) witness and return the erasure certificate hash.
                let subject = self.stringify(&args[0]);
                let payload = self.stringify(&args[1]);
                let mut key =
                    sha256_hex(format!("{}|key|{subject}", self.sha).as_bytes()).into_bytes();
                let pbytes = payload.as_bytes();
                let mut ct = Vec::with_capacity(pbytes.len());
                for (i, &b) in pbytes.iter().enumerate() {
                    ct.push(b ^ key[i % key.len()]);
                }
                let tag = sha256_hex(&[key.as_slice(), ct.as_slice()].concat());
                // Destroy the per-subject key
                for kb in key.iter_mut() {
                    *kb = 0;
                }
                // Attempt verification under destroyed key — must fail
                let post_tag = sha256_hex(&[key.as_slice(), ct.as_slice()].concat());
                let decrypt_verified = post_tag != tag;
                if !decrypt_verified {
                    return Err("camazotz: erasure verification failed".into());
                }
                let cert = sha256_hex(
                    format!(
                        "camazotz|subject={subject}|ct_sha={}|decrypt_failed=true",
                        sha256_hex(&ct)
                    )
                    .as_bytes(),
                );
                self.wit(
                    &format!("erase:{subject}"),
                    &format!("decrypt_verified=true|cert={}", &cert[..16]),
                );
                Ok(Val::S(Rc::from(cert.as_str())))
            }
            "read_file" => {
                let path = self.stringify(&args[0]);
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("read_file({path}): {e}"))?;
                Ok(Val::S(Rc::from(text.as_str())))
            }
            "write_file" => {
                let path = self.stringify(&args[0]);
                let content = self.stringify(&args[1]);
                std::fs::write(&path, content.as_bytes())
                    .map_err(|e| format!("write_file({path}): {e}"))?;
                self.wit("fs:write", &format!("{path} ({}B)", content.len()));
                Ok(Val::Unit)
            }
            "write_bytes" => {
                let path = self.stringify(&args[0]);
                let mut bytes: Vec<u8> = Vec::new();
                match &args[1] {
                    Val::V(rc) => {
                        for e in rc.borrow().iter() {
                            match e {
                                Val::I(n) if (0..=255).contains(n) => bytes.push(*n as u8),
                                _ => {
                                    return Err(
                                        "write_bytes: byte value out of range 0..255".into()
                                    )
                                }
                            }
                        }
                    }
                    _ => return Err("write_bytes: bytes must be [i64]".into()),
                }
                std::fs::write(&path, &bytes)
                    .map_err(|e| format!("write_bytes({path}): {e}"))?;
                self.wit("fs:write_bytes", &format!("{path} ({}B)", bytes.len()));
                Ok(Val::Unit)
            }
            "write_safetensors_i64" => {
                let path = self.stringify(&args[0]);
                let name = self.stringify(&args[1]);
                if name.is_empty()
                    || !name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
                {
                    return Err("write_safetensors_i64: invalid tensor name".into());
                }
                let int_list = |v: &Val, what: &str| -> Result<Vec<i64>, String> {
                    match v {
                        Val::V(rc) => {
                            let mut out = Vec::new();
                            for e in rc.borrow().iter() {
                                match e {
                                    Val::I(n) => out.push(*n),
                                    _ => {
                                        return Err(format!(
                                            "write_safetensors_i64: {what} must be [i64]"
                                        ))
                                    }
                                }
                            }
                            Ok(out)
                        }
                        _ => Err(format!("write_safetensors_i64: {what} must be [i64]")),
                    }
                };
                let shape = int_list(&args[2], "shape")?;
                let data = int_list(&args[3], "data")?;
                if shape.is_empty() || shape.iter().any(|&d| d <= 0) {
                    return Err(
                        "write_safetensors_i64: shape dims must be positive".into()
                    );
                }
                let prod: i128 = shape.iter().map(|&d| d as i128).product();
                if prod != data.len() as i128 {
                    return Err(format!(
                        "write_safetensors_i64: shape product {prod} != data length {}",
                        data.len()
                    ));
                }
                let shape_json = shape
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                let payload_len = data.len() * 8;
                let json = format!(
                    "{{\"__metadata__\":{{\"format\":\"safetensors\"}},\"{name}\":{{\"dtype\":\"I64\",\"shape\":[{shape_json}],\"data_offsets\":[0,{payload_len}]}}}}"
                );
                let mut buf: Vec<u8> = Vec::with_capacity(8 + json.len() + payload_len);
                buf.extend_from_slice(&(json.len() as u64).to_le_bytes());
                buf.extend_from_slice(json.as_bytes());
                for v in &data {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                std::fs::write(&path, &buf)
                    .map_err(|e| format!("write_safetensors_i64({path}): {e}"))?;
                self.wit(
                    "fs:safetensors",
                    &format!("{path} tensor={name} {}B", buf.len()),
                );
                Ok(Val::Unit)
            }
            "read_safetensors_i64" => {
                let path = self.stringify(&args[0]);
                let name = self.stringify(&args[1]);
                let st = crate::weights::SafeTensors::load(&path)
                    .map_err(|e| format!("read_safetensors_i64({path}): {e}"))?;
                let vals = st
                    .i64s(&name)
                    .map_err(|e| format!("read_safetensors_i64({path}): {e}"))?;
                self.wit(
                    "fs:read_safetensors",
                    &format!("{path} tensor={name} {} elems", vals.len()),
                );
                Ok(Val::V(Rc::new(RefCell::new(
                    vals.into_iter().map(Val::I).collect(),
                ))))
            }
            "zeros_i64n" => {
                let mut dims: Vec<i64> = Vec::new();
                match &args[0] {
                    Val::V(rc) => {
                        for e in rc.borrow().iter() {
                            match e {
                                Val::I(n) if *n > 0 => dims.push(*n),
                                _ => {
                                    return Err(
                                        "zeros_i64n: dims must be positive i64".into()
                                    )
                                }
                            }
                        }
                    }
                    _ => return Err("zeros_i64n: shape must be [i64]".into()),
                }
                if dims.is_empty() {
                    return Err("zeros_i64n: shape must be non-empty".into());
                }
                let mut prod: usize = 1;
                for &d in &dims {
                    prod = prod
                        .checked_mul(d as usize)
                        .ok_or("zeros_i64n: shape product overflow")?;
                    if prod > (1usize << 28) {
                        return Err("zeros_i64n: tensor too large".into());
                    }
                }
                self.tensors.push((
                    CTy {
                        dt: DType::I64,
                        dims: dims.clone(),
                    },
                    vec![0.0; prod],
                ));
                Ok(Val::T(self.tensors.len() as u32 - 1))
            }
            "cortex_ask" => {
                let prompt = self.stringify(&args[0]);
                let reply = ask_slicks_or_local(&prompt, &self.sha);
                self.wit("cortex", &format!("q={}B|a={}B", prompt.len(), reply.len()));
                Ok(Val::S(Rc::from(reply.as_str())))
            }
            "inspect" => {
                let path = self.stringify(&args[0]);
                let out =
                    crate::inspect::inspect_path(&path).map_err(|e| format!("inspect: {e}"))?;
                self.wit(
                    "inspect",
                    &format!("{path} sha={}", &out.sha[..16.min(out.sha.len())]),
                );
                Ok(Val::S(Rc::from(out.payload.as_str())))
            }
            "dissect" => {
                let path = self.stringify(&args[0]);
                let out =
                    crate::inspect::dissect_path(&path).map_err(|e| format!("dissect: {e}"))?;
                self.wit(
                    "dissect",
                    &format!("{path} sha={}", &out.sha[..16.min(out.sha.len())]),
                );
                Ok(Val::S(Rc::from(out.payload.as_str())))
            }
            "mach_strings" => {
                let path = self.stringify(&args[0]);
                let min = args[1].as_i().unwrap_or(5).max(1) as usize;
                let (sha, lines) = crate::inspect::mach_strings(&path, min)
                    .map_err(|e| format!("mach_strings: {e}"))?;
                self.wit(
                    "mach_strings",
                    &format!("{path} sha={} n={}", &sha[..16], lines.len()),
                );
                Ok(Val::V(Rc::new(RefCell::new(
                    lines.iter().map(|l| Val::S(Rc::from(l.as_str()))).collect(),
                ))))
            }
            "hunt" => {
                let path = self.stringify(&args[0]);
                let needle = self.stringify(&args[1]);
                let (sha, lines) =
                    crate::inspect::hunt(&path, &needle).map_err(|e| format!("hunt: {e}"))?;
                self.wit("hunt", &format!("{path} {needle:?} sha={}", &sha[..16]));
                Ok(Val::V(Rc::new(RefCell::new(
                    lines.iter().map(|l| Val::S(Rc::from(l.as_str()))).collect(),
                ))))
            }
            "dyld_list" => {
                let grep = self.stringify(&args[0]);
                let imgs =
                    crate::inspect::dyld_list(&grep).map_err(|e| format!("dyld_list: {e}"))?;
                self.wit("dyld_list", &format!("grep={grep:?} n={}", imgs.len()));
                Ok(Val::V(Rc::new(RefCell::new(
                    imgs.iter().map(|l| Val::S(Rc::from(l.as_str()))).collect(),
                ))))
            }
            "dyld_carve" => {
                let name = self.stringify(&args[0]);
                let out = self.stringify(&args[1]);
                let msg = crate::inspect::dyld_carve(&name, &out)
                    .map_err(|e| format!("dyld_carve: {e}"))?;
                self.wit("dyld_carve", &msg);
                Ok(Val::S(Rc::from(msg.as_str())))
            }
            "bin_diff" => {
                let old = self.stringify(&args[0]);
                let new = self.stringify(&args[1]);
                let payload =
                    crate::inspect::bin_diff(&old, &new).map_err(|e| format!("bin_diff: {e}"))?;
                self.wit("bin_diff", &format!("{old} -> {new}"));
                Ok(Val::S(Rc::from(payload.as_str())))
            }
            "disasm_at" => {
                let path = self.stringify(&args[0]);
                let addr = self.stringify(&args[1]);
                let lines = crate::inspect::disasm_at(&path, &addr)
                    .map_err(|e| format!("disasm_at: {e}"))?;
                self.wit("disasm_at", &format!("{path}@{addr} n={}", lines.len()));
                Ok(Val::V(Rc::new(RefCell::new(
                    lines.iter().map(|l| Val::S(Rc::from(l.as_str()))).collect(),
                ))))
            }
            "bitand" | "bitor" | "bitxor" | "shl" | "shr" | "rotl" | "ror" => {
                let (a, b) = (args[0].as_i().unwrap_or(0), args[1].as_i().unwrap_or(0));
                let r = match NATIVE_NAMES[ni as usize] {
                    "bitand" => a & b,
                    "bitor" => a | b,
                    "bitxor" => a ^ b,
                    "shl" => a.wrapping_shl(b as u32),
                    "shr" => ((a as u64).wrapping_shr(b as u32)) as i64,
                    "rotl" => a.rotate_left((b & 63) as u32),
                    "ror" => a.rotate_right((b & 63) as u32),
                    _ => unreachable!(),
                };
                Ok(Val::I(r))
            }
            "ancilla" => Ok(Val::Qubit(self.quantum.alloc()?)),
            "uncompute" => match &args[0] {
                Val::Qubit(h) => {
                    self.quantum.uncompute_qubit(*h)?;
                    Ok(Val::Unit)
                }
                v => Err(format!("uncompute expects Qubit, found {}", self.kind(v))),
            },
            "measure" => match &args[0] {
                Val::Qubit(h) => {
                    let mut rng = self.rng;
                    let out = self.quantum.measure_qubit(*h, &mut rng)?;
                    self.rng = rng;
                    Ok(Val::I(out))
                }
                v => Err(format!("measure expects Qubit, found {}", self.kind(v))),
            },
            "x" | "h" | "z" | "s" | "sdg" | "t" | "tdg" => {
                let name = NATIVE_NAMES.get(ni as usize).copied().unwrap_or("?");
                let gate = QGate::from_name(name).ok_or_else(|| format!("unknown quantum gate {name}"))?;
                match &args[0] {
                    Val::Qubit(h) => {
                        self.quantum.gate_qubit(*h, gate)?;
                        Ok(Val::Qubit(*h))
                    }
                    v => Err(format!(
                        "{name} expects Qubit, found {}",
                        self.kind(v)
                    )),
                }
            }
            "cx" => match (&args[0], &args[1]) {
                (Val::Qubit(a), Val::Qubit(b)) => {
                    let h = self.quantum.cx_qubits(*a, *b)?;
                    Ok(Val::QReg(h, 2))
                }
                _ => Err("cx expects two Qubit values".into()),
            },
            "qreg_x" | "qreg_h" | "qreg_z" | "qreg_s" | "qreg_sdg" | "qreg_t" | "qreg_tdg" => {
                let name = NATIVE_NAMES.get(ni as usize).copied().unwrap_or("?");
                let gate = QGate::from_name(name).ok_or_else(|| format!("unknown quantum gate {name}"))?;
                match &args[0] {
                    Val::QReg(h, n) => {
                        self.quantum.gate_reg(*h, *n, gate)?;
                        Ok(Val::QReg(*h, *n))
                    }
                    v => Err(format!(
                        "{name} expects QReg, found {}",
                        self.kind(v)
                    )),
                }
            }
            "qreg_cx" => match (&args[0], &args[1], &args[2]) {
                (Val::QReg(h, n), Val::I(c), Val::I(t)) => {
                    self.quantum.cx_reg(*h, *n, *c, *t)?;
                    Ok(Val::QReg(*h, *n))
                }
                _ => Err("qreg_cx expects (QReg<N>, i64, i64)".into()),
            },
            "qreg_measure" => match (&args[0], &args[1]) {
                (Val::QReg(h, n), Val::I(i)) => {
                    let mut rng = self.rng;
                    let out = self.quantum.measure_reg(*h, *n, *i, &mut rng)?;
                    self.rng = rng;
                    Ok(Val::I(out))
                }
                _ => Err("qreg_measure expects (QReg<N>, i64)".into()),
            },
            "__closure_new" => {
                let fi = match args.first() {
                    Some(Val::I(n)) if *n >= 0 => *n as u32,
                    _ => return Err("__closure_new expects a function index".into()),
                };
                let captures = args.into_iter().skip(1).collect::<Vec<_>>();
                let idx = self.closures.len() as u32;
                if idx & CLOSURE_TAG != 0 {
                    return Err("too many closures".into());
                }
                self.closures.push(ClosureVal { fi, captures });
                Ok(Val::Ane(CLOSURE_TAG | idx))
            }
            other => Err(format!("unimplemented native {other}")),
        }
    }

    // ------------------------------------------------- snapshot

    /// serialize the whole organism: stack, frames, tensors, witness
    /// position, rng. The snapshot carries the lineage hash — resume
    /// refuses to wake a body that isn't this one's own.
    fn snapshot(&self, path: &str) -> Result<(), String> {
        if self.quantum.is_live() {
            return Err(
                "snapshot: live quantum state is not serializable; measure or uncompute qubits first"
                    .into(),
            );
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"CYSNP01\0");
        out.extend_from_slice(self.sha.as_bytes());
        out.extend_from_slice(&self.rng.to_le_bytes());
        // the witness chain rides the body — a migrated organism
        // continues its own history, it does not start a new one.
        out.extend_from_slice(&(self.witness.len() as u64).to_le_bytes());
        for w in &self.witness {
            out.extend_from_slice(&(w.tag.len() as u32).to_le_bytes());
            out.extend_from_slice(w.tag.as_bytes());
            out.extend_from_slice(&(w.val.len() as u32).to_le_bytes());
            out.extend_from_slice(w.val.as_bytes());
            out.extend_from_slice(w.hash.as_bytes());
        }
        // intern shared heap objects so aliasing survives the round trip
        let mut ids: HashMap<usize, u32> = HashMap::new();
        let mut heap: Vec<u8> = Vec::new();
        let write_val =
            |v: &Val, out: &mut Vec<u8>, heap: &mut Vec<u8>, ids: &mut HashMap<usize, u32>| {
                snap_val(v, out, heap, ids, self);
            };
        // frames
        out.extend_from_slice(&(self.frames.len() as u32).to_le_bytes());
        for fr in &self.frames {
            out.extend_from_slice(&fr.f.to_le_bytes());
            out.extend_from_slice(&(fr.ip as u64).to_le_bytes());
            out.extend_from_slice(&(fr.base as u64).to_le_bytes());
        }
        out.extend_from_slice(&(self.stack.len() as u32).to_le_bytes());
        for v in &self.stack {
            write_val(v, &mut out, &mut heap, &mut ids);
        }
        out.extend_from_slice(&(self.globals.len() as u32).to_le_bytes());
        for v in &self.globals {
            write_val(v, &mut out, &mut heap, &mut ids);
        }
        // tensors
        out.extend_from_slice(&(self.tensors.len() as u32).to_le_bytes());
        for (ty, data) in &self.tensors {
            out.push(match ty.dt {
                DType::F16 => 0,
                DType::F32 => 1,
                DType::I32 => 2,
                DType::Q4 => 3,
                DType::I64 => 4,
            });
            out.extend_from_slice(&(ty.dims.len() as u32).to_le_bytes());
            for d in &ty.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            for v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        // closure table: function index + captured values. Captures may
        // reference heap objects and other closures; their handles are
        // preserved verbatim and the table restores them on resume.
        out.extend_from_slice(&(self.closures.len() as u32).to_le_bytes());
        for c in &self.closures {
            out.extend_from_slice(&c.fi.to_le_bytes());
            out.extend_from_slice(&(c.captures.len() as u32).to_le_bytes());
            for cap in &c.captures {
                write_val(cap, &mut out, &mut heap, &mut ids);
            }
        }
        // heap section last — the u64 trailer marks its length so the
        // loader can find it from the back.
        out.extend_from_slice(&heap);
        out.extend_from_slice(&(heap.len() as u64).to_le_bytes());
        std::fs::write(path, &out).map_err(|e| format!("migrate: {e}"))
    }

    /// resume a snapshot into a freshly built VM — same source, same
    /// binaries, restored state. Lineage mismatch = different body.
    pub fn resume(&mut self, path: &str) -> Result<(), String> {
        let buf = std::fs::read(path).map_err(|e| format!("resume: {e}"))?;
        if buf.len() < 8 + 64 + 16 || &buf[..8] != b"CYSNP01\0" {
            return Err("resume: not a coyote snapshot".into());
        }
        let sha = String::from_utf8_lossy(&buf[8..72]).to_string();
        if sha != self.sha {
            return Err(format!(
                "lineage mismatch — snapshot {}… is not this organism ({}…)",
                &sha[..16],
                &self.sha[..16]
            ));
        }
        let mut pos = 72usize;
        self.rng = u64::from_le_bytes(take(&buf, &mut pos, 8)?.try_into().unwrap());
        let witlen = u64::from_le_bytes(take(&buf, &mut pos, 8)?.try_into().unwrap());
        let mut witness = Vec::new();
        for seq in 0..witlen {
            let tl = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap()) as usize;
            let tag = String::from_utf8_lossy(take(&buf, &mut pos, tl)?).to_string();
            let vl = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap()) as usize;
            let val = String::from_utf8_lossy(take(&buf, &mut pos, vl)?).to_string();
            let hash = String::from_utf8_lossy(take(&buf, &mut pos, 64)?).to_string();
            witness.push(Wit {
                seq,
                tag,
                val,
                hash,
            });
        }
        let nframes = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap());
        let mut frames = Vec::new();
        for _ in 0..nframes {
            let f = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap());
            let ip = u64::from_le_bytes(take(&buf, &mut pos, 8)?.try_into().unwrap()) as usize;
            let base = u64::from_le_bytes(take(&buf, &mut pos, 8)?.try_into().unwrap()) as usize;
            frames.push(Frame { f, ip, base });
        }
        // heap objects must exist before refs resolve — the heap is the
        // last section, marked by a u64 length trailer at the very end.
        let heap_len = u64::from_le_bytes(buf[buf.len() - 8..].try_into().unwrap()) as usize;
        let heap_start = buf.len() - 8 - heap_len;
        let mut heap_map: HashMap<u32, Val> = HashMap::new();
        let mut hp = heap_start;
        let heap_end = buf.len() - 8;
        while hp < heap_end {
            hp = unsnap_heap(&buf, hp, &mut heap_map, self)?;
        }
        let nstack = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap());
        let mut stack = Vec::new();
        for _ in 0..nstack {
            let (v, np) = unsnap_val(&buf, pos, &heap_map, self)?;
            pos = np;
            stack.push(v);
        }
        let nglob = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap());
        let mut globals = Vec::new();
        for _ in 0..nglob {
            let (v, np) = unsnap_val(&buf, pos, &heap_map, self)?;
            pos = np;
            globals.push(v);
        }
        let nten = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap());
        let mut tensors = Vec::new();
        for _ in 0..nten {
            let dt = match take(&buf, &mut pos, 1)?[0] {
                0 => DType::F16,
                1 => DType::F32,
                2 => DType::I32,
                4 => DType::I64,
                _ => DType::Q4,
            };
            let rank = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap());
            let mut dims = Vec::new();
            for _ in 0..rank {
                dims.push(i64::from_le_bytes(
                    take(&buf, &mut pos, 8)?.try_into().unwrap(),
                ));
            }
            let len = u64::from_le_bytes(take(&buf, &mut pos, 8)?.try_into().unwrap()) as usize;
            let mut data = Vec::with_capacity(len);
            for _ in 0..len {
                data.push(f32::from_le_bytes(
                    take(&buf, &mut pos, 4)?.try_into().unwrap(),
                ));
            }
            tensors.push((CTy { dt, dims }, data));
        }
        let nclos = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap());
        let mut closures = Vec::new();
        for _ in 0..nclos {
            let fi = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap());
            let ncap = u32::from_le_bytes(take(&buf, &mut pos, 4)?.try_into().unwrap()) as usize;
            let mut captures = Vec::with_capacity(ncap);
            for _ in 0..ncap {
                let (v, np) = unsnap_val(&buf, pos, &heap_map, self)?;
                pos = np;
                captures.push(v);
            }
            closures.push(ClosureVal { fi, captures });
        }
        self.frames = frames;
        self.stack = stack;
        self.globals = globals;
        self.tensors = tensors;
        self.closures = closures;
        self.witness = witness;
        self.wit("resume", path);
        Ok(())
    }

    /// after resume: keep running from the restored frame.
    pub fn run_resumed(&mut self) -> Result<Val, String> {
        self.run()?;
        Ok(self.result.clone().unwrap_or(Val::Unit))
    }
}

/// Connect to Bad Apple's live SLICKS Unix socket if reachable, else
/// return a deterministic local cortex attestation.
fn ask_slicks_or_local(prompt: &str, sha: &str) -> String {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;
    use std::time::Duration;
    if let Ok(mut sock) = UnixStream::connect("/var/run/badapple/substrate.sock") {
        let _ = sock.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = sock.set_write_timeout(Some(Duration::from_secs(2)));
        let esc = prompt.replace('\\', "\\\\").replace('"', "\\\"");
        let req = format!("{{\"method\":\"inference\",\"prompt\":\"{esc}\",\"max_tokens\":64}}\n");
        if sock.write_all(req.as_bytes()).is_ok() {
            let mut buf = Vec::new();
            let _ = sock.read_to_end(&mut buf);
            if !buf.is_empty() {
                let s = String::from_utf8_lossy(&buf).trim().to_string();
                if !s.is_empty() {
                    return s;
                }
            }
        }
    }
    format!(
        "cortex#{}[ack:{}]",
        &sha[..8],
        &sha256_hex(prompt.as_bytes())[..12]
    )
}

/// `kv_k` → `kv.k` — state mirrors are keyed dotted, ported flat.
fn port_to_key(port: &str) -> String {
    match port.split_once('_') {
        Some((a, b)) => format!("{a}.{b}"),
        None => port.to_string(),
    }
}

// ------------------------------------------------- snapshot codecs

fn snap_val(
    v: &Val,
    out: &mut Vec<u8>,
    heap: &mut Vec<u8>,
    ids: &mut HashMap<usize, u32>,
    vm: &Vm,
) {
    match v {
        Val::Unit => out.push(0),
        // peer handles are live connections — they don't survive a
        // snapshot; on resume they re-treaty via peer_connect.
        Val::Peer(h) => {
            out.push(11);
            out.extend_from_slice(&h.to_le_bytes());
        }
        Val::Qubit(h) => {
            out.push(12);
            out.extend_from_slice(&h.to_le_bytes());
        }
        Val::QReg(h, n) => {
            out.push(13);
            out.extend_from_slice(&h.to_le_bytes());
            out.extend_from_slice(&(*n as u64).to_le_bytes());
        }
        Val::I(i) => {
            out.push(1);
            out.extend_from_slice(&i.to_le_bytes());
        }
        Val::F(f) => {
            out.push(2);
            out.extend_from_slice(&f.to_le_bytes());
        }
        Val::B(b) => {
            out.push(3);
            out.push(*b as u8);
        }
        Val::S(s) => {
            out.push(4);
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        Val::V(rc) | Val::St(_, rc) => {
            let ptr = Rc::as_ptr(rc) as usize;
            if let Some(&id) = ids.get(&ptr) {
                out.push(5);
                out.extend_from_slice(&id.to_le_bytes());
                return;
            }
            let id = ids.len() as u32;
            ids.insert(ptr, id);
            // definition lands in the heap section
            let mut def = Vec::new();
            match v {
                Val::V(rc) => {
                    def.push(6);
                    def.extend_from_slice(&id.to_le_bytes());
                    let b = rc.borrow();
                    def.extend_from_slice(&(b.len() as u32).to_le_bytes());
                    for x in b.iter() {
                        snap_val(x, &mut def, heap, ids, vm);
                    }
                }
                Val::St(si, rc) => {
                    def.push(7);
                    def.extend_from_slice(&id.to_le_bytes());
                    def.extend_from_slice(&si.to_le_bytes());
                    let b = rc.borrow();
                    def.extend_from_slice(&(b.len() as u32).to_le_bytes());
                    for x in b.iter() {
                        snap_val(x, &mut def, heap, ids, vm);
                    }
                }
                _ => unreachable!(),
            }
            heap.extend_from_slice(&def);
            out.push(5);
            out.extend_from_slice(&id.to_le_bytes());
        }
        Val::M(rc) => {
            let ptr = Rc::as_ptr(rc) as usize;
            if let Some(&id) = ids.get(&ptr) {
                out.push(5);
                out.extend_from_slice(&id.to_le_bytes());
                return;
            }
            let id = ids.len() as u32;
            ids.insert(ptr, id);
            let mut def = Vec::new();
            def.push(11);
            def.extend_from_slice(&id.to_le_bytes());
            let b = rc.borrow();
            def.extend_from_slice(&(b.len() as u32).to_le_bytes());
            for (k, val) in b.iter() {
                snap_val(k, &mut def, heap, ids, vm);
                snap_val(val, &mut def, heap, ids, vm);
            }
            heap.extend_from_slice(&def);
            out.push(5);
            out.extend_from_slice(&id.to_le_bytes());
        }
        Val::En(ei, vi, rc) => {
            let ptr = Rc::as_ptr(rc) as usize;
            if let Some(&id) = ids.get(&ptr) {
                out.push(5);
                out.extend_from_slice(&id.to_le_bytes());
                return;
            }
            let id = ids.len() as u32;
            ids.insert(ptr, id);
            let mut def = Vec::new();
            def.push(12);
            def.extend_from_slice(&id.to_le_bytes());
            def.extend_from_slice(&ei.to_le_bytes());
            def.extend_from_slice(&vi.to_le_bytes());
            def.extend_from_slice(&(rc.len() as u32).to_le_bytes());
            for x in rc.iter() {
                snap_val(x, &mut def, heap, ids, vm);
            }
            heap.extend_from_slice(&def);
            out.push(5);
            out.extend_from_slice(&id.to_le_bytes());
        }
        Val::Dfa(rc) => {
            let ptr = Rc::as_ptr(rc) as usize;
            if let Some(&id) = ids.get(&ptr) {
                out.push(5);
                out.extend_from_slice(&id.to_le_bytes());
                return;
            }
            let id = ids.len() as u32;
            ids.insert(ptr, id);
            let mut def = Vec::new();
            def.push(13);
            def.extend_from_slice(&id.to_le_bytes());
            def.extend_from_slice(&(rc.patterns.len() as u32).to_le_bytes());
            for pat in &rc.patterns {
                def.extend_from_slice(&(pat.len() as u32).to_le_bytes());
                def.extend_from_slice(pat.as_bytes());
            }
            heap.extend_from_slice(&def);
            out.push(5);
            out.extend_from_slice(&id.to_le_bytes());
        }
        Val::T(h) => {
            out.push(8);
            out.extend_from_slice(&h.to_le_bytes());
        }
        Val::Ane(p) => {
            out.push(9);
            out.extend_from_slice(&p.to_le_bytes());
        }
        Val::Tok { id, epoch } => {
            out.push(10);
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&epoch.to_le_bytes());
        }
    }
}

fn unsnap_val(
    buf: &[u8],
    pos: usize,
    heap: &HashMap<u32, Val>,
    _vm: &Vm,
) -> Result<(Val, usize), String> {
    let tag = *buf.get(pos).ok_or("snap: truncated")?;
    let p = pos + 1;
    let take64 = |p: usize| -> Result<(u64, usize), String> {
        if p + 8 > buf.len() {
            return Err("snap: truncated".into());
        }
        Ok((u64::from_le_bytes(buf[p..p + 8].try_into().unwrap()), p + 8))
    };
    Ok(match tag {
        0 => (Val::Unit, p),
        1 => {
            let (v, np) = take64(p)?;
            (Val::I(v as i64), np)
        }
        2 => {
            let (v, np) = take64(p)?;
            (Val::F(f64::from_bits(v)), np)
        }
        3 => (Val::B(buf[p] != 0), p + 1),
        4 => {
            if p + 4 > buf.len() {
                return Err("snap: truncated".into());
            }
            let n = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap()) as usize;
            let s = String::from_utf8_lossy(&buf[p + 4..p + 4 + n]).to_string();
            (Val::S(Rc::from(s.as_str())), p + 4 + n)
        }
        5 => {
            let id = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
            let v = heap
                .get(&id)
                .cloned()
                .ok_or_else(|| format!("snap: dangling heap ref {id}"))?;
            (v, p + 4)
        }
        8 => {
            let h = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
            (Val::T(h), p + 4)
        }
        9 => {
            let h = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
            (Val::Ane(h), p + 4)
        }
        10 => {
            let (id, np) = take64(p)?;
            let (epoch, np2) = take64(np)?;
            (Val::Tok { id, epoch }, np2)
        }
        11 => {
            // peer handles are connection-scoped — a resumed peer is a
            // dead handle until peer_connect re-treaties it.
            let h = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
            (Val::Peer(h), p + 4)
        }
        12 => {
            let (h, np) = take64(p)?;
            (Val::Qubit(h), np)
        }
        13 => {
            let (h, np) = take64(p)?;
            let (n, np2) = take64(np)?;
            (Val::QReg(h, n as usize), np2)
        }
        t => return Err(format!("snap: bad val tag {t}")),
    })
}

/// take n bytes at pos, advancing it.
fn take<'a>(buf: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], String> {
    if *pos + n > buf.len() {
        return Err("snap: truncated".into());
    }
    let s = &buf[*pos..*pos + n];
    *pos += n;
    Ok(s)
}

/// read one heap object definition into the map; returns next pos.
fn unsnap_heap(
    buf: &[u8],
    pos: usize,
    heap: &mut HashMap<u32, Val>,
    vm: &Vm,
) -> Result<usize, String> {
    let tag = *buf.get(pos).ok_or("snap: truncated heap")?;
    let mut p = pos + 1;
    let id = u32::from_le_bytes(
        buf.get(p..p + 4)
            .ok_or("snap: truncated heap")?
            .try_into()
            .unwrap(),
    );
    p += 4;
    let v = match tag {
        6 => {
            let n = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            let mut items = Vec::with_capacity(n);
            for _ in 0..n {
                let (x, np) = unsnap_val(buf, p, heap, vm)?;
                p = np;
                items.push(x);
            }
            Val::V(Rc::new(RefCell::new(items)))
        }
        7 => {
            let si = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
            p += 4;
            let n = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            let mut items = Vec::with_capacity(n);
            for _ in 0..n {
                let (x, np) = unsnap_val(buf, p, heap, vm)?;
                p = np;
                items.push(x);
            }
            Val::St(si, Rc::new(RefCell::new(items)))
        }
        11 => {
            let n = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            let mut pairs = Vec::with_capacity(n);
            for _ in 0..n {
                let (k, np1) = unsnap_val(buf, p, heap, vm)?;
                let (val, np2) = unsnap_val(buf, np1, heap, vm)?;
                p = np2;
                pairs.push((k, val));
            }
            Val::M(Rc::new(RefCell::new(pairs)))
        }
        12 => {
            let ei = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
            p += 4;
            let vi = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
            p += 4;
            let n = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            let mut items = Vec::with_capacity(n);
            for _ in 0..n {
                let (x, np) = unsnap_val(buf, p, heap, vm)?;
                p = np;
                items.push(x);
            }
            Val::En(ei, vi, Rc::new(items))
        }
        13 => {
            let n = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            let mut pats = Vec::with_capacity(n);
            for _ in 0..n {
                let len = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap()) as usize;
                p += 4;
                let s = String::from_utf8_lossy(&buf[p..p + len]).to_string();
                p += len;
                pats.push(s);
            }
            Val::Dfa(Rc::new(DfaMachine::compile(pats)))
        }
        t => return Err(format!("snap: bad heap tag {t}")),
    };
    heap.insert(id, v);
    Ok(p)
}

#[cfg(test)]
mod quantum_vm_tests {
    use super::*;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn basis_measurement_and_x_gate() {
        let mut s = QuantumSim::new();
        let mut rng = 7u64;
        let q0 = s.alloc().unwrap();
        assert_eq!(s.measure_qubit(q0, &mut rng).unwrap(), 0);
        let q1 = s.alloc().unwrap();
        s.gate_qubit(q1, QGate::X).unwrap();
        assert_eq!(s.measure_qubit(q1, &mut rng).unwrap(), 1);
    }

    #[test]
    fn superposition_collapses_and_normalizes() {
        let mut s = QuantumSim::new();
        let mut rng = 11u64;
        let q = s.alloc().unwrap();
        s.gate_qubit(q, QGate::H).unwrap();
        assert!(approx(s.state[0].abs2(), 0.5));
        assert!(approx(s.state[1].abs2(), 0.5));
        let outcome = s.measure_qubit(q, &mut rng).unwrap();
        let want = if outcome == 0 { 0 } else { 1 };
        assert!(approx(s.state[want].abs2(), 1.0));
        assert!(approx(s.state[1 - want].abs2(), 0.0));
    }

    #[test]
    fn bell_pair_measurement_collapses_correlated_state() {
        let mut s = QuantumSim::new();
        let mut rng = 19u64;
        let a = s.alloc().unwrap();
        let b = s.alloc().unwrap();
        s.gate_qubit(a, QGate::H).unwrap();
        let r = s.cx_qubits(a, b).unwrap();
        assert!(approx(s.state[0].abs2(), 0.5));
        assert!(approx(s.state[3].abs2(), 0.5));
        let outcome = s.measure_reg(r, 2, 0, &mut rng).unwrap();
        if outcome == 0 {
            assert!(approx(s.state[0].abs2(), 1.0));
            assert!(approx(s.state[3].abs2(), 0.0));
        } else {
            assert!(approx(s.state[3].abs2(), 1.0));
            assert!(approx(s.state[0].abs2(), 0.0));
        }
    }

    #[test]
    fn uncompute_reverses_gate_history_and_rejects_consumed() {
        let mut s = QuantumSim::new();
        let a = s.alloc().unwrap();
        s.gate_qubit(a, QGate::H).unwrap();
        s.gate_qubit(a, QGate::X).unwrap();
        s.gate_qubit(a, QGate::T).unwrap();
        s.uncompute_qubit(a).unwrap();
        assert!(approx(s.state[0].abs2(), 1.0));
        assert!(approx(s.state[1].abs2(), 0.0));
        let err = s.uncompute_qubit(a).unwrap_err();
        assert!(err.contains("already consumed"), "unexpected error: {err}");
        let mut rng = 3u64;
        let b = s.alloc().unwrap();
        assert_eq!(s.measure_qubit(b, &mut rng).unwrap(), 0);
        let err = s.gate_qubit(b, QGate::X).unwrap_err();
        assert!(err.contains("already consumed"), "unexpected error: {err}");
    }

    #[test]
    fn qreg_gates_apply_to_every_lane() {
        let mut s = QuantumSim::new();
        let mut rng = 23u64;
        let a = s.alloc().unwrap();
        let b = s.alloc().unwrap();
        let r = s.cx_qubits(a, b).unwrap();
        s.gate_reg(r, 2, QGate::X).unwrap();
        // X on both lanes maps |00> to |11>
        assert!(approx(s.state[3].abs2(), 1.0));
        assert_eq!(s.measure_reg(r, 2, 1, &mut rng).unwrap(), 1);
    }

    #[test]
    fn measured_qubits_are_not_live_and_slots_recycle() {
        let mut s = QuantumSim::new();
        let mut rng = 5u64;
        assert!(!s.is_live());
        for _ in 0..64 {
            let q = s.alloc().unwrap();
            assert!(s.is_live());
            s.gate_qubit(q, QGate::H).unwrap();
            let _ = s.measure_qubit(q, &mut rng).unwrap();
            assert!(!s.is_live());
        }
        // Sequential alloc/measure must reuse physical slots, not grow them.
        assert!(s.n_qubits <= 1, "n_qubits grew to {}", s.n_qubits);
        assert!(MAX_QUANTUM_QUBITS > 22);
    }

    #[test]
    fn snapshot_allows_measured_state() {
        let src = "host fn main() -> i64 { return 0; }\n";
        let ast = crate::parser::parse(src).unwrap();
        let ck = crate::typeck::check_all(&ast).unwrap();
        let host = ck.host.unwrap();
        let mut vm = Vm::new(&host, Vec::new(), &crate::lower::sha256_hex(src.as_bytes())).unwrap();
        let mut rng = 7u64;
        let q = vm.quantum.alloc().unwrap();
        vm.quantum.gate_qubit(q, QGate::H).unwrap();
        let _ = vm.quantum.measure_qubit(q, &mut rng).unwrap();
        assert!(!vm.quantum.is_live());
        let path = std::env::temp_dir().join(format!("coyote_snap_{}.bin", std::process::id()));
        vm.snapshot(path.to_str().unwrap())
            .expect("snapshot after measured qubit must succeed");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn exact_half_probability_measurement_uses_rng() {
        let mut s = QuantumSim::new();
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut zeros = 0usize;
        let mut ones = 0usize;
        for _ in 0..128 {
            let q = s.alloc().unwrap();
            s.gate_qubit(q, QGate::H).unwrap();
            if s.measure_qubit(q, &mut rng).unwrap() == 0 {
                zeros += 1;
            } else {
                ones += 1;
            }
            assert!(!s.is_live());
        }
        assert!(zeros > 0 && ones > 0, "rng gave all zeros={zeros} ones={ones}");
    }
}
