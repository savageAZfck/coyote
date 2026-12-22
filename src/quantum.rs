//! Quantum gate lowering for the host stratum.
//!
//! Linear `Qubit` / `QReg<N>` operations are lowered into a real gate-level
//! DAG. Each node is a concrete primitive operation (`X`, `H`, `CX`,
//! `Measure`, `Ancilla`, ...) over numbered quantum wires. Native calls are
//! never left as pass-through handles in this output: `cx(a, b)` becomes a
//! `Cx` node, `x(a)` becomes an `X` node on `a`'s wire, `measure(q)` becomes a
//! `Measure` node with a classical result bit, and `uncompute(a)` emits the
//! inverse gate sequence for that wire.

use crate::hostck::{HE, HProgram, HS, HT, RTy, NATIVE_NAMES};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantumGateKind {
    Alloc,
    X,
    H,
    Z,
    S,
    Sdg,
    T,
    Tdg,
    Cx,
    Measure,
    Uncompute,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantumGate {
    pub kind: QuantumGateKind,
    pub wire: u32,
    /// Target wire for `Cx`; unused for single-qubit gates.
    pub wire2: Option<u32>,
    /// Classical result bit for `Measure`.
    pub cbit: Option<u32>,
    /// Indices of the preceding gate nodes this node depends on.
    pub deps: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct QuantumDag {
    pub gates: Vec<QuantumGate>,
    pub n_wires: u32,
    pub n_cbits: u32,
    /// Wires returned by the entry function (for Qubit / QReg returns).
    pub outputs: Vec<u32>,
    /// Returned classical bit, when `main` returns a measurement.
    pub return_cbit: Option<u32>,
    /// Returned constant integer, when `main` returns a literal.
    pub return_int: Option<i64>,
}

#[derive(Clone, Debug)]
enum QVal {
    Qubit(u32),
    QReg(Vec<u32>),
    Cbit(u32),
    Int(i64),
    Unit,
}

#[derive(Clone, Debug)]
enum HistOp {
    Alloc,
    X,
    H,
    Z,
    S,
    Sdg,
    T,
    Tdg,
    Cx(u32, u32),
}

struct Lowerer<'a> {
    host: &'a HProgram,
    dag: QuantumDag,
    env: Vec<HashMap<String, QVal>>,
    history: Vec<Vec<HistOp>>,
    last_gate: Vec<Option<usize>>,
    depth: usize,
}

impl<'a> Lowerer<'a> {
    fn new(host: &'a HProgram) -> Self {
        Self {
            host,
            dag: QuantumDag::default(),
            env: vec![HashMap::new()],
            history: Vec::new(),
            last_gate: Vec::new(),
            depth: 0,
        }
    }

    fn alloc_wire(&mut self) -> u32 {
        let w = self.dag.n_wires;
        self.dag.n_wires += 1;
        self.history.push(vec![HistOp::Alloc]);
        self.last_gate.push(None);
        let g = self.emit_kind(QuantumGateKind::Alloc, w, None, None, &[w]);
        let _ = g;
        w
    }

    fn emit_kind(
        &mut self,
        kind: QuantumGateKind,
        wire: u32,
        wire2: Option<u32>,
        cbit: Option<u32>,
        wires: &[u32],
    ) -> usize {
        let mut deps = Vec::new();
        for &w in wires {
            if let Some(Some(prev)) = self.last_gate.get(w as usize) {
                if !deps.contains(prev) {
                    deps.push(*prev);
                }
            }
        }
        let idx = self.dag.gates.len();
        self.dag.gates.push(QuantumGate {
            kind,
            wire,
            wire2,
            cbit,
            deps,
        });
        for &w in wires {
            if let Some(slot) = self.last_gate.get_mut(w as usize) {
                *slot = Some(idx);
            }
        }
        idx
    }

    fn emit_single(&mut self, kind: QuantumGateKind, w: u32) {
        self.emit_kind(kind, w, None, None, &[w]);
        if let Some(h) = self.history.get_mut(w as usize) {
            h.push(match kind {
                QuantumGateKind::X => HistOp::X,
                QuantumGateKind::H => HistOp::H,
                QuantumGateKind::Z => HistOp::Z,
                QuantumGateKind::S => HistOp::S,
                QuantumGateKind::Sdg => HistOp::Sdg,
                QuantumGateKind::T => HistOp::T,
                QuantumGateKind::Tdg => HistOp::Tdg,
                _ => return,
            });
        }
    }

    fn emit_cx(&mut self, ctrl: u32, tgt: u32) {
        if ctrl == tgt {
            return;
        }
        self.emit_kind(QuantumGateKind::Cx, ctrl, Some(tgt), None, &[ctrl, tgt]);
        if let Some(h) = self.history.get_mut(ctrl as usize) {
            h.push(HistOp::Cx(ctrl, tgt));
        }
        if let Some(h) = self.history.get_mut(tgt as usize) {
            h.push(HistOp::Cx(ctrl, tgt));
        }
    }

    fn emit_measure(&mut self, w: u32) -> u32 {
        let cbit = self.dag.n_cbits;
        self.dag.n_cbits += 1;
        self.emit_kind(QuantumGateKind::Measure, w, None, Some(cbit), &[w]);
        cbit
    }

    fn uncompute(&mut self, w: u32) -> Result<(), String> {
        let mut popped = Vec::new();
        let hist = self
            .history
            .get_mut(w as usize)
            .ok_or_else(|| format!("uncompute: unknown wire {w}"))?;
        let mut found_alloc = false;
        while let Some(op) = hist.pop() {
            if matches!(op, HistOp::Alloc) {
                found_alloc = true;
                break;
            }
            popped.push(op);
        }
        if !found_alloc {
            return Err(format!("uncompute: wire {w} was already released"));
        }
        for op in popped {
            match op {
                HistOp::X => self.emit_single(QuantumGateKind::X, w),
                HistOp::H => self.emit_single(QuantumGateKind::H, w),
                HistOp::Z => self.emit_single(QuantumGateKind::Z, w),
                HistOp::S => self.emit_single(QuantumGateKind::Sdg, w),
                HistOp::Sdg => self.emit_single(QuantumGateKind::S, w),
                HistOp::T => self.emit_single(QuantumGateKind::Tdg, w),
                HistOp::Tdg => self.emit_single(QuantumGateKind::T, w),
                HistOp::Cx(ctrl, tgt) => {
                    // Remove the matching record from the other wire's history.
                    if let Some(other) = self
                        .history
                        .get_mut(if ctrl == w { tgt } else { ctrl } as usize)
                    {
                        if let Some(pos) = other.iter().rposition(|x| matches!(x, HistOp::Cx(c, t) if *c == ctrl && *t == tgt)) {
                            other.remove(pos);
                        }
                    }
                    self.emit_cx(ctrl, tgt);
                    // The inverse CX record was pushed above; remove it from
                    // the uncomputed wire's history because the wire is gone.
                    if let Some(h) = self.history.get_mut(w as usize) {
                        h.pop();
                    }
                }
                HistOp::Alloc => {}
            }
        }
        if let Some(h) = self.history.get_mut(w as usize) {
            h.clear();
        }
        self.emit_kind(QuantumGateKind::Uncompute, w, None, None, &[w]);
        Ok(())
    }

    fn lookup(&self, name: &str) -> Option<QVal> {
        self.env
            .iter()
            .rev()
            .find_map(|s| s.get(name))
            .cloned()
    }

    fn ev(&mut self, e: &HT) -> Result<QVal, String> {
        match &e.e {
            HE::I64(n) => Ok(QVal::Int(*n)),
            HE::Bool(b) => Ok(QVal::Int(i64::from(*b))),
            HE::Var(n) => self
                .lookup(n)
                .ok_or_else(|| format!("quantum lower: unbound variable `{n}`")),
            HE::Native(ni, args) => {
                let name = *NATIVE_NAMES
                    .get(*ni as usize)
                    .ok_or_else(|| format!("quantum lower: unknown native index {ni}"))?;
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(self.ev(a)?);
                }
                self.native(name, vals)
            }
            HE::Call(fi, args) => {
                if self.depth > 64 {
                    return Err("quantum lower: call depth exceeded".into());
                }
                let f = self
                    .host
                    .fns
                    .get(*fi as usize)
                    .ok_or_else(|| format!("quantum lower: unknown function {fi}"))?
                    .clone();
                if args.len() != f.args.len() {
                    return Err(format!("quantum lower: {} arg count mismatch", f.name));
                }
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(self.ev(a)?);
                }
                let mut frame = HashMap::new();
                for ((an, _), v) in f.args.iter().zip(vals) {
                    frame.insert(an.clone(), v);
                }
                self.env.push(frame);
                self.depth += 1;
                let r = self.lower_stmts(&f.body)?;
                self.depth -= 1;
                self.env.pop();
                Ok(r.unwrap_or(QVal::Unit))
            }
            HE::Un(op, a) => {
                let v = self.ev(a)?;
                match (op, v) {
                    (crate::ast::UnOp::Neg, QVal::Int(n)) => Ok(QVal::Int(-n)),
                    (crate::ast::UnOp::Not, QVal::Int(n)) => Ok(QVal::Int(i64::from(n == 0))),
                    _ => Err("quantum lower: unsupported unary expression".into()),
                }
            }
            HE::Bin(op, a, b) => {
                let av = self.ev(a)?;
                let bv = self.ev(b)?;
                match (av, bv) {
                    (QVal::Int(x), QVal::Int(y)) => {
                        let v = match op {
                            crate::ast::BinOp::Add => x.wrapping_add(y),
                            crate::ast::BinOp::Sub => x.wrapping_sub(y),
                            crate::ast::BinOp::Mul => x.wrapping_mul(y),
                            crate::ast::BinOp::Div if y != 0 => x / y,
                            crate::ast::BinOp::Mod if y != 0 => x % y,
                            _ => return Err("quantum lower: unsupported binary expression".into()),
                        };
                        Ok(QVal::Int(v))
                    }
                    _ => Err("quantum lower: unsupported binary expression".into()),
                }
            }
            other => Err(format!(
                "quantum lower: expression {other:?} is not supported in a quantum host function"
            )),
        }
    }

    fn native(&mut self, name: &str, vals: Vec<QVal>) -> Result<QVal, String> {
        match name {
            "ancilla" => Ok(QVal::Qubit(self.alloc_wire())),
            "x" | "h" | "z" | "s" | "sdg" | "t" | "tdg" => {
                let w = match vals.first() {
                    Some(QVal::Qubit(w)) => *w,
                    _ => return Err(format!("quantum lower: {name} expects a Qubit")),
                };
                let kind = match name {
                    "x" => QuantumGateKind::X,
                    "h" => QuantumGateKind::H,
                    "z" => QuantumGateKind::Z,
                    "s" => QuantumGateKind::S,
                    "sdg" => QuantumGateKind::Sdg,
                    "t" => QuantumGateKind::T,
                    _ => QuantumGateKind::Tdg,
                };
                self.emit_single(kind, w);
                Ok(QVal::Qubit(w))
            }
            "cx" => {
                let a = match vals.first() {
                    Some(QVal::Qubit(w)) => *w,
                    _ => return Err("quantum lower: cx expects a control Qubit".into()),
                };
                let b = match vals.get(1) {
                    Some(QVal::Qubit(w)) => *w,
                    _ => return Err("quantum lower: cx expects a target Qubit".into()),
                };
                self.emit_cx(a, b);
                Ok(QVal::QReg(vec![a, b]))
            }
            "uncompute" => {
                let w = match vals.first() {
                    Some(QVal::Qubit(w)) => *w,
                    _ => return Err("quantum lower: uncompute expects a Qubit".into()),
                };
                self.uncompute(w)?;
                Ok(QVal::Unit)
            }
            "measure" => {
                let w = match vals.first() {
                    Some(QVal::Qubit(w)) => *w,
                    _ => return Err("quantum lower: measure expects a Qubit".into()),
                };
                Ok(QVal::Cbit(self.emit_measure(w)))
            }
            "qreg_x" | "qreg_h" | "qreg_z" | "qreg_s" | "qreg_sdg" | "qreg_t" | "qreg_tdg" => {
                let ws = match vals.first() {
                    Some(QVal::QReg(ws)) => ws.clone(),
                    _ => return Err(format!("quantum lower: {name} expects a QReg")),
                };
                let kind = match name {
                    "qreg_x" => QuantumGateKind::X,
                    "qreg_h" => QuantumGateKind::H,
                    "qreg_z" => QuantumGateKind::Z,
                    "qreg_s" => QuantumGateKind::S,
                    "qreg_sdg" => QuantumGateKind::Sdg,
                    "qreg_t" => QuantumGateKind::T,
                    _ => QuantumGateKind::Tdg,
                };
                for &w in &ws {
                    self.emit_single(kind, w);
                }
                Ok(QVal::QReg(ws))
            }
            "qreg_cx" => {
                let ws = match vals.first() {
                    Some(QVal::QReg(ws)) => ws.clone(),
                    _ => return Err("quantum lower: qreg_cx expects a QReg".into()),
                };
                let c = match vals.get(1) {
                    Some(QVal::Int(i)) if *i >= 0 && (*i as usize) < ws.len() => *i as usize,
                    _ => return Err("quantum lower: qreg_cx control index must be a valid constant".into()),
                };
                let t = match vals.get(2) {
                    Some(QVal::Int(i)) if *i >= 0 && (*i as usize) < ws.len() => *i as usize,
                    _ => return Err("quantum lower: qreg_cx target index must be a valid constant".into()),
                };
                self.emit_cx(ws[c], ws[t]);
                Ok(QVal::QReg(ws))
            }
            "qreg_measure" => {
                let ws = match vals.first() {
                    Some(QVal::QReg(ws)) => ws.clone(),
                    _ => return Err("quantum lower: qreg_measure expects a QReg".into()),
                };
                let i = match vals.get(1) {
                    Some(QVal::Int(i)) if *i >= 0 && (*i as usize) < ws.len() => *i as usize,
                    _ => return Err("quantum lower: qreg_measure index must be a valid constant".into()),
                };
                Ok(QVal::Cbit(self.emit_measure(ws[i])))
            }
            "i64" => match vals.first() {
                Some(QVal::Int(i)) => Ok(QVal::Int(*i)),
                Some(QVal::Cbit(c)) => Ok(QVal::Cbit(*c)),
                _ => Err("quantum lower: i64 cast on unsupported value".into()),
            },
            "print" => Ok(QVal::Unit),
            other => Err(format!(
                "quantum lower: native `{other}` is not a quantum gate or supported lowering op"
            )),
        }
    }

    fn lower_stmts(&mut self, body: &[HS]) -> Result<Option<QVal>, String> {
        for s in body {
            match s {
                HS::Let { name, expr, .. } => {
                    let v = self.ev(expr)?;
                    self.env.last_mut().unwrap().insert(name.clone(), v);
                }
                HS::Expr(e) => {
                    let _ = self.ev(e)?;
                }
                HS::Return(Some(e)) => return Ok(Some(self.ev(e)?)),
                HS::Return(None) => return Ok(Some(QVal::Unit)),
                other => {
                    return Err(format!(
                        "quantum lower: statement {other:?} is not supported in a straight-line quantum host function"
                    ))
                }
            }
        }
        Ok(None)
    }
}

/// True when a host program mentions any linear quantum type or gate native.
pub fn uses_quantum(host: &HProgram) -> bool {
    fn ty_linear(t: &RTy) -> bool {
        matches!(t, RTy::Qubit | RTy::QReg(_))
    }
    fn expr_q(e: &HT) -> bool {
        match &e.e {
            HE::Native(ni, args) => {
                let name = NATIVE_NAMES.get(*ni as usize).copied().unwrap_or("");
                matches!(
                    name,
                    "ancilla"
                        | "uncompute"
                        | "measure"
                        | "x"
                        | "h"
                        | "z"
                        | "s"
                        | "sdg"
                        | "t"
                        | "tdg"
                        | "cx"
                        | "qreg_x"
                        | "qreg_h"
                        | "qreg_z"
                        | "qreg_s"
                        | "qreg_sdg"
                        | "qreg_t"
                        | "qreg_tdg"
                        | "qreg_cx"
                        | "qreg_measure"
                ) || args.iter().any(expr_q)
            }
            HE::Call(_, args) => args.iter().any(expr_q),
            HE::Un(_, a) | HE::Transpose(a) | HE::Field(a, _) => expr_q(a),
            HE::Bin(_, a, b) | HE::Index(a, b) => expr_q(a) || expr_q(b),
            _ => false,
        }
    }
    fn stmt_q(s: &HS) -> bool {
        match s {
            HS::Let { expr, .. } => expr_q(expr),
            HS::Assign { expr, .. } => expr_q(expr),
            HS::Store { target, expr } => match target {
                crate::hostck::StoreT::Index(a, b) => expr_q(a) || expr_q(b) || expr_q(expr),
                crate::hostck::StoreT::Field(a, _) => expr_q(a) || expr_q(expr),
            },
            HS::If { cond, then, els } => {
                expr_q(cond) || then.iter().any(stmt_q) || els.iter().any(stmt_q)
            }
            HS::While { cond, body } => expr_q(cond) || body.iter().any(stmt_q),
            HS::For { lo, hi, body, .. } => {
                expr_q(lo) || expr_q(hi) || body.iter().any(stmt_q)
            }
            HS::Match { expr, arms } => {
                expr_q(expr) || arms.iter().any(|(_, _, b)| b.iter().any(stmt_q))
            }
            HS::Return(Some(e)) => expr_q(e),
            HS::Expr(e) => expr_q(e),
            _ => false,
        }
    }
    host.fns.iter().any(|f| {
        f.args.iter().any(|(_, t)| ty_linear(t))
            || ty_linear(&f.ret)
            || f.body.iter().any(stmt_q)
    })
}

/// Lower the host program's `main` entry into a gate-level DAG.
pub fn lower_quantum(host: &HProgram) -> Result<QuantumDag, String> {
    let entry = host
        .entry
        .ok_or_else(|| "quantum lower: no `host fn main` entry".to_string())?;
    let f = host
        .fns
        .get(entry)
        .ok_or_else(|| "quantum lower: bad host entry index".to_string())?;
    if !f.args.is_empty() {
        return Err("quantum lower: `main` must take no arguments".into());
    }
    let mut lowerer = Lowerer::new(host);
    let ret = lowerer
        .lower_stmts(&f.body)?
        .ok_or_else(|| "quantum lower: `main` did not return a value".to_string())?;
    match ret {
        QVal::Unit => {}
        QVal::Int(i) => lowerer.dag.return_int = Some(i),
        QVal::Cbit(c) => lowerer.dag.return_cbit = Some(c),
        QVal::Qubit(w) => lowerer.dag.outputs.push(w),
        QVal::QReg(ws) => lowerer.dag.outputs.extend(ws),
    }
    Ok(lowerer.dag)
}

/// Lower a specific host function with pre-bound wire inputs (used by tests
/// and callers that want a reusable quantum subroutine DAG).
pub fn lower_host_fn(
    host: &HProgram,
    name: &str,
    arg_wires: &[Vec<u32>],
) -> Result<QuantumDag, String> {
    let f = host
        .fns
        .iter()
        .find(|f| f.name == name)
        .ok_or_else(|| format!("quantum lower: unknown host fn `{name}`"))?;
    if f.args.len() != arg_wires.len() {
        return Err(format!("quantum lower: `{name}` arg count mismatch"));
    }
    let mut lowerer = Lowerer::new(host);
    let mut max_wire = 0u32;
    for (ws, (_, ty)) in arg_wires.iter().zip(f.args.iter()) {
        for w in ws {
            max_wire = max_wire.max(*w + 1);
        }
        if matches!(ty, RTy::Qubit) && ws.len() != 1 {
            return Err(format!("quantum lower: `{name}` expects one wire for a Qubit"));
        }
        if let RTy::QReg(n) = ty {
            if ws.len() != *n {
                return Err(format!("quantum lower: `{name}` expects {n} wires for QReg<{n}>"));
            }
        }
    }
    lowerer.dag.n_wires = max_wire;
    lowerer.history = vec![vec![HistOp::Alloc]; max_wire as usize];
    lowerer.last_gate = vec![None; max_wire as usize];
    let mut frame = HashMap::new();
    for ((an, _), ws) in f.args.iter().zip(arg_wires.iter()) {
        let v = if ws.len() == 1 && matches!(f.args.iter().find(|(n, _)| n == an).map(|(_, t)| t), Some(RTy::Qubit)) {
            QVal::Qubit(ws[0])
        } else {
            QVal::QReg(ws.clone())
        };
        frame.insert(an.clone(), v);
    }
    lowerer.env.push(frame);
    let ret = lowerer.lower_stmts(&f.body)?;
    if let Some(v) = ret {
        match v {
            QVal::Unit => {}
            QVal::Int(i) => lowerer.dag.return_int = Some(i),
            QVal::Cbit(c) => lowerer.dag.return_cbit = Some(c),
            QVal::Qubit(w) => lowerer.dag.outputs.push(w),
            QVal::QReg(ws) => lowerer.dag.outputs.extend(ws),
        }
    }
    Ok(lowerer.dag)
}
