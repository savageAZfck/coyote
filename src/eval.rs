//! CPU reference evaluator — executes a TProgram in f32 with
//! f16-quantized weights, so `coyote run` can diff silicon vs. spec.
//! Implements the same `grad` backward rules the lowerer emits.

use crate::ast::{AssignOp, BinOp, DType, Qual, UnOp};
use crate::lower::{init_weight_dims, q4_quantize};
use crate::typeck::{CTy, TExpr, TIndex, TProgram, TStmt, Typed};
use crate::{diag, CResult, Diag};
use std::collections::{HashMap, HashSet};

/// Standard Adam optimizer step ($\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$),
/// with updated weights rounded to fp16 to match the ANE surface representation.
pub fn adam_step(w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], step: usize, lr: f64) {
    let b1 = 0.9f32;
    let b2 = 0.999f32;
    // fp16-safe epsilon (1e-2 prevents sub-ULP fp16 gradient noise near 0
    // from amplifying into a ±lr sign flip on step 0).
    let eps = 1e-2f32;
    let t = (step + 1) as i32;
    let bc1 = 1.0 - b1.powi(t);
    let bc2 = 1.0 - b2.powi(t);
    let lr = lr as f32;
    for i in 0..w.len().min(g.len()) {
        let gi = g[i];
        m[i] = b1 * m[i] + (1.0 - b1) * gi;
        v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
        let mhat = m[i] / bc1;
        let vhat = v[i] / bc2;
        let nw = w[i] - lr * mhat / (vhat.sqrt() + eps);
        w[i] = half::f16::from_f32(nw).to_f32();
    }
}

#[derive(Debug, Clone)]
pub enum Val {
    V(Vec<f32>),
    S(f64),
}

impl Val {
    fn vec(&self, n: usize) -> Vec<f32> {
        match self {
            Val::V(v) => v.clone(),
            Val::S(x) => vec![*x as f32; n],
        }
    }
}

/// Exact-integer lane domain for i64 tensor evaluation: the reference
/// evaluator stores lanes as f32, so integer values are exact only
/// below 2^24. Anything outside fails closed instead of rounding.
fn lanes_to_ints(v: &[f32]) -> CResult<Vec<i64>> {
    let mut out = Vec::with_capacity(v.len());
    for &x in v {
        if !x.is_finite() || x.fract() != 0.0 || x.abs() > 16777216.0 {
            return diag(
                "i64 tensor lane outside the exact-integer domain (|v| <= 2^24 and integral required)",
                0,
                0,
            );
        }
        out.push(x as i64);
    }
    Ok(out)
}

fn ints_to_lanes(v: &[i64]) -> CResult<Vec<f32>> {
    let mut out = Vec::with_capacity(v.len());
    for &x in v {
        if x.abs() > 16777216 {
            return diag(
                "i64 tensor result outside the exact-integer domain (|v| <= 2^24 required)",
                0,
                0,
            );
        }
        out.push(x as f32);
    }
    Ok(out)
}

/// Transpose a flat [cols, rows] storage buffer into declared
/// [rows, cols] row-major order (param storage is [N, K]).
fn transp_storage<T: Copy>(flat: &[T], rows: usize, cols: usize) -> Vec<T> {
    let mut out = vec![flat[0]; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = flat[c * rows + r];
        }
    }
    out
}

/// f16-quantized weights — identical bytes to the emitted blobs.
fn qw(name: &str, dims: &[usize]) -> Vec<f32> {
    init_weight_dims(name, dims)
        .iter()
        .map(|&v| half::f16::from_f32(v).to_f32())
        .collect()
}

pub struct Evaluator<'a> {
    p: &'a TProgram,
    env: Vec<HashMap<String, Val>>,
    /// host-provided trainable weights ([N, K] storage)
    pvals: HashMap<String, Vec<f32>>,
    /// host-provided state surfaces ([T, D] row-major, keyed by mil port)
    svals: HashMap<String, Vec<f32>>,
    /// Typed node → forward value (AD tape)
    defs: HashMap<usize, Val>,
    tape: HashMap<String, Typed>,
    /// tape insertion order — the drain walks it in reverse so each
    /// shared let's merged adjoint propagates exactly once.
    tape_order: Vec<String>,
    /// accumulated adjoints for tape-bound names (DAG, not tree)
    tape_adj: HashMap<String, Vec<f32>>,
    /// positive-only needs_grad memo — `true` is stable across query
    /// depths; `false` is depth-dependent and never cached.
    ng_memo: HashMap<String, bool>,
    /// names on the needs_grad recursion stack — self-aliasing tape
    /// defs (shadowing) would otherwise recurse forever.
    ng_visiting: HashSet<String>,
    grads: HashMap<String, Val>,
    in_grad: bool,
    /// trainable param → updated value (post-run)
    updates: Vec<(String, Vec<f32>)>,
}

impl<'a> Evaluator<'a> {
    pub fn new(p: &'a TProgram) -> Self {
        Self {
            p,
            env: vec![HashMap::new()],
            pvals: HashMap::new(),
            svals: HashMap::new(),
            defs: HashMap::new(),
            tape: HashMap::new(),
            tape_order: Vec::new(),
            tape_adj: HashMap::new(),
            ng_memo: HashMap::new(),
            ng_visiting: HashSet::new(),
            grads: HashMap::new(),
            in_grad: false,
            updates: Vec::new(),
        }
    }

    /// provide current trainable weights ([N, K] storage) — the same
    /// bytes the driver writes into the param surfaces.
    pub fn set_params(&mut self, vals: HashMap<String, Vec<f32>>) {
        self.pvals = vals;
    }

    /// provide current state surfaces ([T,D] row-major, keyed by mil
    /// port `kv_k`) — the same bytes the driver feeds back.
    pub fn set_states(&mut self, vals: HashMap<String, Vec<f32>>) {
        self.svals = vals;
    }

    /// trainable updates produced by the run: (param, [N,K] values).
    pub fn param_updates(&self) -> &[(String, Vec<f32>)] {
        &self.updates
    }

    pub fn run(&mut self, inputs: &HashMap<String, Vec<f32>>) -> CResult<Vec<f32>> {
        for (arg, port) in &self.p.arg_ports {
            if let Some(v) = inputs.get(port) {
                self.env[0].insert(arg.clone(), Val::V(v.clone()));
            } else {
                return diag(format!("missing input {port}"), 0, 0);
            }
        }
        // bind trainable params to their current weights ([N, K] storage)
        for tp in &self.p.params {
            if tp.qual == Qual::Trainable {
                let n = tp.ty.numel().max(1) as usize;
                let ed: Vec<usize> = if tp.ty.dims.len() == 2 {
                    vec![tp.ty.dims[1] as usize, tp.ty.dims[0] as usize]
                } else {
                    vec![n]
                };
                let v = self
                    .pvals
                    .get(&tp.name)
                    .cloned()
                    .unwrap_or_else(|| qw(&tp.name, &ed));
                self.env[0].insert(tp.name.clone(), Val::V(v));
            }
        }
        // bind state fields — zero-init unless the host fed back updates
        for (key, port, ty) in &self.p.states {
            let n = ty.numel().max(1) as usize;
            let v = self
                .svals
                .get(port)
                .cloned()
                .unwrap_or_else(|| vec![0.0; n]);
            self.env[0].insert(key.clone(), Val::V(v));
        }
        for s in &self.p.body {
            self.stmt(s)?;
        }
        let v = self.expr(&self.p.ret)?;
        Ok(v.vec(self.p.ret.ty.numel().max(1) as usize))
    }

    fn lookup(&self, name: &str) -> Option<Val> {
        for s in self.env.iter().rev() {
            if let Some(v) = s.get(name) {
                return Some(v.clone());
            }
        }
        None
    }

    fn is_param(&self, name: &str) -> Option<&CTy> {
        self.p.params.iter().find(|t| t.name == name).map(|t| &t.ty)
    }

    fn param_val(&self, name: &str) -> CResult<Val> {
        let t = self
            .p
            .params
            .iter()
            .find(|t| t.name == name)
            .ok_or(())
            .map_err(|_| Diag {
                msg: format!("no param {name}"),
                line: 0,
                col: 0,
            })?;
        // storage is always [N, K] for matrices — matches emitted blobs
        // and the packed runtime layout.
        let expect: Vec<usize> = if t.ty.dims.len() == 2 {
            vec![t.ty.dims[1] as usize, t.ty.dims[0] as usize]
        } else {
            vec![t.ty.numel() as usize]
        };
        let v =
            crate::weights::resolve(name, Some(&expect), t.src.as_deref(), qw).map_err(|m| {
                Diag {
                    msg: m,
                    line: 0,
                    col: 0,
                }
            })?;
        let v = if t.ty.dt == DType::Q4 {
            q4_quantize(&v)
        } else if t.ty.dt == DType::I64 {
            // Integer params evaluate exactly — no f16 round-trip.
            v
        } else {
            v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect()
        };
        Ok(Val::V(v))
    }

    fn fwd(&mut self, e: &Typed) -> CResult<Val> {
        if let TExpr::Ident(s) = &e.e {
            if let Some(v) = self.lookup(s) {
                return Ok(v);
            }
            if self.is_param(s).is_some() {
                return self.param_val(s);
            }
        }
        if let Some(v) = self.defs.get(&(e as *const Typed as usize)) {
            return Ok(v.clone());
        }
        self.expr(e)
    }

    fn expr(&mut self, e: &Typed) -> CResult<Val> {
        let v = self.expr_inner(e)?;
        self.defs.insert(e as *const Typed as usize, v.clone());
        Ok(v)
    }

    fn expr_inner(&mut self, e: &Typed) -> CResult<Val> {
        match &e.e {
            TExpr::Lit(f) => Ok(Val::S(*f)),
            TExpr::Int(n) => Ok(Val::S(*n as f64)),
            TExpr::Ident(s) => {
                if let Some(v) = self.lookup(s) {
                    Ok(v)
                } else {
                    self.param_val(s)
                }
            }
            TExpr::Unary(UnOp::Neg, a) => {
                let v = self.expr(a)?;
                Ok(match v {
                    Val::S(x) => Val::S(-x),
                    Val::V(v) => Val::V(v.iter().map(|x| -x).collect()),
                })
            }
            TExpr::Unary(UnOp::Not, a) => {
                let n = e.ty.numel().max(1) as usize;
                let v = self.expr(a)?;
                let out: Vec<f32> = v
                    .vec(n)
                    .iter()
                    .map(|&x| if x == 0.0 { 1.0 } else { 0.0 })
                    .collect();
                if e.ty.is_scalar() {
                    Ok(Val::S(out[0] as f64))
                } else {
                    Ok(Val::V(out))
                }
            }
            TExpr::Bin(op, a, b) => {
                let n = e.ty.numel().max(1) as usize;
                match op {
                    BinOp::MatMul => {
                        if e.ty.dt == crate::ast::DType::I64 {
                            // Exact integer contraction (checked i64 sums).
                            // Param operands arrive in [N, K] storage —
                            // transpose them to declared order first.
                            let mut xv = lanes_to_ints(&self.expr(a)?.vec(a.ty.numel() as usize))?;
                            if let TExpr::Ident(s) = &a.e {
                                if self.is_param(s).is_some() && a.ty.dims.len() == 2 {
                                    xv = transp_storage(
                                        &xv,
                                        a.ty.dims[0] as usize,
                                        a.ty.dims[1] as usize,
                                    );
                                }
                            }
                            let mut yv = lanes_to_ints(&self.expr(b)?.vec(b.ty.numel() as usize))?;
                            if let TExpr::Ident(s) = &b.e {
                                if self.is_param(s).is_some() && b.ty.dims.len() == 2 {
                                    yv = transp_storage(
                                        &yv,
                                        b.ty.dims[0] as usize,
                                        b.ty.dims[1] as usize,
                                    );
                                }
                            }
                            let (m, kdim) = if a.ty.dims.len() == 1 {
                                (1usize, a.ty.dims[0] as usize)
                            } else {
                                (a.ty.dims[0] as usize, a.ty.dims[1] as usize)
                            };
                            let n2 = b.ty.dims[1] as usize;
                            let mut out: Vec<i64> = Vec::with_capacity(m * n2);
                            for i in 0..m {
                                for j in 0..n2 {
                                    let mut acc: i64 = 0;
                                    for k in 0..kdim {
                                        let term = xv[i * kdim + k]
                                            .checked_mul(yv[k * n2 + j])
                                            .ok_or_else(|| Diag {
                                                msg: "i64 matmul overflow".into(),
                                                line: 0,
                                                col: 0,
                                            })?;
                                        acc = acc.checked_add(term).ok_or_else(|| Diag {
                                            msg: "i64 matmul overflow".into(),
                                            line: 0,
                                            col: 0,
                                        })?;
                                    }
                                    out.push(acc);
                                }
                            }
                            return Ok(Val::V(ints_to_lanes(&out)?));
                        }
                        let mut x = self.expr(a)?.vec(a.ty.numel() as usize);
                        // A param lhs arrives in [N, K] storage; the
                        // loops below index it in declared order.
                        if let TExpr::Ident(s) = &a.e {
                            if self.is_param(s).is_some() && a.ty.dims.len() == 2 {
                                x = transp_storage(
                                    &x,
                                    a.ty.dims[0] as usize,
                                    a.ty.dims[1] as usize,
                                );
                            }
                        }
                        // state-field rhs: `s @ kv.v` contracts dim 0
                        // (scores→values), `q @ kv.k.T` contracts dim 1
                        // of the [T,D] storage (query→scores).
                        let sf: Option<(String, bool)> = match &b.e {
                            TExpr::Field(bx, f) => match &bx.e {
                                TExpr::Ident(s) => Some((format!("{s}.{f}"), false)),
                                _ => None,
                            },
                            TExpr::Transpose(i) => match &i.e {
                                TExpr::Field(bx, f) => match &bx.e {
                                    TExpr::Ident(s) => Some((format!("{s}.{f}"), true)),
                                    _ => None,
                                },
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some((key, transposed)) = sf {
                            // field storage is [T, D] row-major
                            let (t, d) = match &b.e {
                                TExpr::Field(..) => (b.ty.dims[0] as usize, b.ty.dims[1] as usize),
                                TExpr::Transpose(i) => {
                                    (i.ty.dims[0] as usize, i.ty.dims[1] as usize)
                                }
                                _ => unreachable!(),
                            };
                            let v = self
                                .lookup(&key)
                                .ok_or(())
                                .map_err(|_| Diag {
                                    msg: format!("unbound state {key}"),
                                    line: 0,
                                    col: 0,
                                })?
                                .vec(t * d);
                            let nn = b.ty.dims[1] as usize;
                            let mut out = vec![0f32; nn];
                            if transposed {
                                // q @ kv.k.T → out[t] = Σ_d q_d·v[t,d]
                                for t2 in 0..t {
                                    let mut acc = 0f32;
                                    for d2 in 0..d {
                                        acc += x[d2] * v[t2 * d + d2];
                                    }
                                    out[t2] = acc;
                                }
                            } else {
                                // s @ kv.v → out[d] = Σ_t s_t·v[t,d]
                                for d2 in 0..d {
                                    let mut acc = 0f32;
                                    for t2 in 0..t {
                                        acc += x[t2] * v[t2 * d + d2];
                                    }
                                    out[d2] = acc;
                                }
                            }
                            return Ok(Val::V(out));
                        }
                        let (pname, is_trans) = match &b.e {
                            TExpr::Ident(s) => (s.clone(), false),
                            TExpr::Transpose(i) => match &i.e {
                                TExpr::Ident(s) => (s.clone(), true),
                                _ => return diag("eval: bad matmul rhs", 0, 0),
                            },
                            _ => return diag("eval: bad matmul rhs", 0, 0),
                        };
                        // [N, K] storage — runtime weights come via env
                        let mut w = match self.lookup(&pname) {
                            Some(v) => v.vec(0),
                            None => self.param_val(&pname)?.vec(0),
                        };
                        let k = *a.ty.dims.last().unwrap_or(&1) as usize;
                        let nn = b.ty.dims[1] as usize;
                        if is_trans {
                            if let Some(pty) = self.is_param(&pname) {
                                if pty.dims[0] == b.ty.dims[1]
                                    && pty.dims[1] == b.ty.dims[0]
                                    && pty.dims[0] != pty.dims[1]
                                {
                                    // `w` was stored `[K, N]`, transpose to `[N, K]`
                                    let mut wt = vec![0.0f32; nn * k];
                                    for r in 0..k {
                                        for c in 0..nn {
                                            wt[c * k + r] = w[r * nn + c];
                                        }
                                    }
                                    w = wt;
                                }
                            }
                        }
                        let m = if a.ty.dims.len() == 2 {
                            a.ty.dims[0] as usize
                        } else {
                            1
                        };
                        let mut out = vec![0f32; m * nn];
                        for br in 0..m {
                            for j in 0..nn {
                                let mut acc = 0f32;
                                for i in 0..k {
                                    acc += x[br * k + i] * w[j * k + i];
                                }
                                out[br * nn + j] = acc;
                            }
                        }
                        Ok(Val::V(out))
                    }
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                        if e.ty.dt == crate::ast::DType::I64 {
                            // Exact integer lanes: checked i64 arithmetic,
                            // floor division (arithmetic shift semantics
                            // for power-of-two divisors), domain-guarded.
                            // Param operands arrive in [N, K] storage —
                            // transpose rank-2 ones to declared order.
                            let mut x = lanes_to_ints(&self.expr(a)?.vec(n))?;
                            if let TExpr::Ident(s) = &a.e {
                                if self.is_param(s).is_some() && a.ty.dims.len() == 2 {
                                    x = transp_storage(
                                        &x,
                                        a.ty.dims[0] as usize,
                                        a.ty.dims[1] as usize,
                                    );
                                }
                            }
                            let mut y = lanes_to_ints(&self.expr(b)?.vec(n))?;
                            if let TExpr::Ident(s) = &b.e {
                                if self.is_param(s).is_some() && b.ty.dims.len() == 2 {
                                    y = transp_storage(
                                        &y,
                                        b.ty.dims[0] as usize,
                                        b.ty.dims[1] as usize,
                                    );
                                }
                            }
                            let mut out: Vec<i64> = Vec::with_capacity(n);
                            for i in 0..n {
                                let (xi, yi) = (x[i], y[i]);
                                let r = match op {
                                    BinOp::Add => xi.checked_add(yi),
                                    BinOp::Sub => xi.checked_sub(yi),
                                    BinOp::Mul => xi.checked_mul(yi),
                                    _ => {
                                        if yi == 0 {
                                            return diag(
                                                "i64 tensor division by zero",
                                                0,
                                                0,
                                            );
                                        }
                                        xi.checked_div_euclid(yi)
                                    }
                                };
                                match r {
                                    Some(v) => out.push(v),
                                    None => {
                                        return diag(
                                            "i64 tensor arithmetic overflow",
                                            0,
                                            0,
                                        )
                                    }
                                }
                            }
                            return Ok(Val::V(ints_to_lanes(&out)?));
                        }
                        let x = self.expr(a)?.vec(n);
                        let y = self.expr(b)?.vec(n);
                        let f: fn(f32, f32) -> f32 = match op {
                            BinOp::Add => |x, y| x + y,
                            BinOp::Sub => |x, y| x - y,
                            BinOp::Mul => |x, y| x * y,
                            _ => |x, y| x / y,
                        };
                        Ok(Val::V(x.iter().zip(&y).map(|(&a, &b)| f(a, b)).collect()))
                    }
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge => {
                        let x = self.expr(a)?;
                        let y = self.expr(b)?;
                        let xv = x.vec(n);
                        let yv = y.vec(n);
                        let ints = a.ty.dt == DType::I64 && b.ty.dt == DType::I64;
                        let xi = if ints { Some(lanes_to_ints(&xv)?) } else { None };
                        let yi = if ints { Some(lanes_to_ints(&yv)?) } else { None };
                        let mut out = Vec::with_capacity(n);
                        for i in 0..n {
                            let truth = if let (Some(xi), Some(yi)) = (&xi, &yi) {
                                match op {
                                    BinOp::Eq => xi[i] == yi[i],
                                    BinOp::Ne => xi[i] != yi[i],
                                    BinOp::Lt => xi[i] < yi[i],
                                    BinOp::Gt => xi[i] > yi[i],
                                    BinOp::Le => xi[i] <= yi[i],
                                    BinOp::Ge => xi[i] >= yi[i],
                                    _ => unreachable!(),
                                }
                            } else {
                                match op {
                                    BinOp::Eq => xv[i] == yv[i],
                                    BinOp::Ne => xv[i] != yv[i],
                                    BinOp::Lt => xv[i] < yv[i],
                                    BinOp::Gt => xv[i] > yv[i],
                                    BinOp::Le => xv[i] <= yv[i],
                                    BinOp::Ge => xv[i] >= yv[i],
                                    _ => unreachable!(),
                                }
                            };
                            out.push(if truth { 1.0 } else { 0.0 });
                        }
                        if e.ty.is_scalar() {
                            Ok(Val::S(out[0] as f64))
                        } else {
                            Ok(Val::V(out))
                        }
                    }
                    BinOp::And | BinOp::Or => {
                        let x = self.expr(a)?.vec(n);
                        let y = self.expr(b)?.vec(n);
                        let out: Vec<f32> = x
                            .iter()
                            .zip(&y)
                            .map(|(&x, &y)| {
                                let truth = if matches!(op, BinOp::And) {
                                    x != 0.0 && y != 0.0
                                } else {
                                    x != 0.0 || y != 0.0
                                };
                                if truth { 1.0 } else { 0.0 }
                            })
                            .collect();
                        if e.ty.is_scalar() {
                            Ok(Val::S(out[0] as f64))
                        } else {
                            Ok(Val::V(out))
                        }
                    }
                    _ => diag("eval: unsupported binary op", 0, 0),
                }
            }
            TExpr::Transpose(inner) => {
                let v = self.expr(inner)?.vec(inner.ty.numel() as usize);
                let (r, c) = (inner.ty.dims[0] as usize, inner.ty.dims[1] as usize);
                let mut out = vec![0.0f32; r * c];
                for i in 0..r {
                    for j in 0..c {
                        out[j * r + i] = v[i * c + j];
                    }
                }
                Ok(Val::V(out))
            }
            TExpr::Call(name, args, _) => {
                if name == "__ret" {
                    return self.expr(&args[0]);
                }
                if name == "__broadcast" {
                    let n = e.ty.numel().max(1) as usize;
                    let v = self.expr(&args[0])?;
                    return Ok(Val::V(v.vec(n)));
                }
                if name == "__index" {
                    let base = self.expr(&args[0])?.vec(args[0].ty.numel().max(1) as usize);
                    let idx = self.expr(&args[1])?.vec(1)[0];
                    if !idx.is_finite() || idx.fract() != 0.0 {
                        return diag("runtime tensor index must be an integer", 0, 0);
                    }
                    let i = idx as i64;
                    if i < 0 || i as usize >= base.len() {
                        return diag(format!("runtime tensor index {i} out of bounds"), 0, 0);
                    }
                    return Ok(Val::S(base[i as usize] as f64));
                }
                if name == "__select" {
                    let cond = self.expr(&args[0])?;
                    if let Val::S(c) = cond {
                        return if c != 0.0 {
                            self.expr(&args[1])
                        } else {
                            self.expr(&args[2])
                        };
                    }
                    let n = e.ty.numel().max(1) as usize;
                    let cv = cond.vec(n);
                    let tv = self.expr(&args[1])?.vec(n);
                    let ev = self.expr(&args[2])?.vec(n);
                    let mut out = Vec::with_capacity(n);
                    for i in 0..n {
                        out.push(if cv[i] != 0.0 { tv[i] } else { ev[i] });
                    }
                    return Ok(Val::V(out));
                }
                if name == "__for" {
                    let lo = self.expr(&args[0])?.vec(1)[0];
                    let hi = self.expr(&args[1])?.vec(1)[0];
                    let var = match &args[3].e {
                        TExpr::Ident(s) => s.clone(),
                        _ => return diag("internal: __for missing loop variable", 0, 0),
                    };
                    if !lo.is_finite() || !hi.is_finite() || lo.fract() != 0.0 || hi.fract() != 0.0 {
                        return diag("runtime tensor `for` bounds must be integers", 0, 0);
                    }
                    let mut last = Val::S(0.0);
                    let prev = self.env.last().and_then(|m| m.get(&var).cloned());
                    let mut i = lo as i64;
                    let end = hi as i64;
                    while i < end {
                        self.env.last_mut().unwrap().insert(var.clone(), Val::S(i as f64));
                        if let TExpr::Block(stmts, tail) = &args[2].e {
                            for s in stmts {
                                self.stmt(s)?;
                            }
                            last = self.expr(tail)?;
                        } else {
                            last = self.expr(&args[2])?;
                        }
                        i += 1;
                    }
                    match prev {
                        Some(v) => {
                            self.env.last_mut().unwrap().insert(var, v);
                        }
                        None => {
                            self.env.last_mut().unwrap().remove(&var);
                        }
                    }
                    return Ok(last);
                }
                if name == "gather" || name == "embed" {
                    let synth = Typed {
                        e: TExpr::Bin(
                            BinOp::MatMul,
                            Box::new(args[1].clone()),
                            Box::new(args[0].clone()),
                        ),
                        ty: e.ty.clone(),
                    };
                    return self.expr(&synth);
                }
                let n = e.ty.numel().max(1) as usize;
                match name.as_str() {
                    "shl" | "shr" => {
                        // Integer lane shifts (logical, amount masked to
                        // 0..64 like the host natives). Exact-domain
                        // guarded like other i64 lane arithmetic.
                        let x = lanes_to_ints(&self.expr(&args[0])?.vec(n))?;
                        let amt = lanes_to_ints(&self.expr(&args[1])?.vec(1))?[0];
                        let s = (amt & 63) as u32;
                        let out: Vec<i64> = x
                            .iter()
                            .map(|&v| {
                                if name.as_str() == "shl" {
                                    ((v as u64) << s) as i64
                                } else {
                                    ((v as u64) >> s) as i64
                                }
                            })
                            .collect();
                        Ok(Val::V(ints_to_lanes(&out)?))
                    }
                    "relu" | "sigmoid" | "tanh" | "silu" | "softmax" | "gelu" => {
                        let x = self.expr(&args[0])?.vec(n);
                        let out: Vec<f32> = match name.as_str() {
                            "relu" => x.iter().map(|v| v.max(0.0)).collect(),
                            "sigmoid" => x.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect(),
                            "tanh" => x.iter().map(|&v| v.tanh()).collect(),
                            "silu" => x.iter().map(|&v| v / (1.0 + (-v).exp())).collect(),
                            "gelu" => x
                                .iter()
                                .map(|&v| {
                                    let u = 0.7978845608028654f32 * (v + 0.044715 * v * v * v);
                                    0.5 * v * (1.0 + u.tanh())
                                })
                                .collect(),
                            _ => {
                                let m = x.iter().cloned().fold(f32::MIN, f32::max);
                                let ex: Vec<f32> = x.iter().map(|&v| (v - m).exp()).collect();
                                let s: f32 = ex.iter().sum();
                                ex.iter().map(|&v| v / s).collect()
                            }
                        };
                        Ok(Val::V(out))
                    }
                    "concat" => {
                        let mut a = self.expr(&args[0])?.vec(args[0].ty.numel() as usize);
                        let b = self.expr(&args[1])?.vec(args[1].ty.numel() as usize);
                        a.extend_from_slice(&b);
                        Ok(Val::V(a))
                    }
                    "rsoftmax" => {
                        // per-row softmax over the last dim — what
                        // attention actually means. The flat `softmax`
                        // normalizes over the whole tensor; this one
                        // normalizes each row independently. Rows are
                        // summed sequentially like the flat variant,
                        // so a row-parallel backend stays bit-exact.
                        let x = self.expr(&args[0])?.vec(n);
                        let r = args[0].ty.dims[0] as usize;
                        let c = args[0].ty.dims[1] as usize;
                        let mut out = vec![0f32; n];
                        for i in 0..r {
                            let row = &x[i * c..(i + 1) * c];
                            let m = row.iter().cloned().fold(f32::MIN, f32::max);
                            let mut s = 0.0f32;
                            for j in 0..c {
                                let e = (row[j] - m).exp();
                                out[i * c + j] = e;
                                s += e;
                            }
                            for j in 0..c {
                                out[i * c + j] /= s;
                            }
                        }
                        Ok(Val::V(out))
                    }
                    "rmsnorm" => {
                        let x = self.expr(&args[0])?.vec(n);
                        let w = match &args[1].e {
                            TExpr::Ident(s) if self.lookup(s).is_none() => {
                                self.param_val(s)?.vec(n)
                            }
                            _ => self.expr(&args[1])?.vec(n),
                        };
                        let ms = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
                        let r = (ms + 1e-5).sqrt().recip();
                        Ok(Val::V(x.iter().zip(&w).map(|(&a, &b)| a * r * b).collect()))
                    }
                    "decide" => {
                        // pointer-head verdict: q = hq @ wq,
                        // s_i = (hos_i @ wk)·q / √P, probs = softmax(s).
                        let d = args[0].ty.dims[0] as usize;
                        let k_ = args[1].ty.dims[0] as usize;
                        let p_ = args[2].ty.dims[1] as usize;
                        let aval = |i: usize, n2: usize, ev: &mut Self| -> CResult<Vec<f32>> {
                            match &args[i].e {
                                TExpr::Ident(s) if ev.lookup(s).is_none() => {
                                    Ok(ev.param_val(s)?.vec(n2))
                                }
                                _ => Ok(ev.expr(&args[i])?.vec(n2)),
                            }
                        };
                        let hq = aval(0, d, self)?;
                        let hos = aval(1, k_ * d, self)?;
                        let wq = aval(2, d * p_, self)?;
                        let wk = aval(3, d * p_, self)?;
                        // wq/wk declared [D,P] but param storage is
                        // transposed [P,D]: flat[p*D+d] = logical[d,p].
                        let mut q = vec![0f32; p_];
                        for j in 0..p_ {
                            for i in 0..d {
                                q[j] += hq[i] * wq[j * d + i];
                            }
                        }
                        let scale = 1.0 / (p_ as f32).sqrt();
                        let mut s = vec![0f32; k_];
                        for i in 0..k_ {
                            let mut acc = 0f32;
                            for j in 0..p_ {
                                let mut kv = 0f32;
                                for m in 0..d {
                                    kv += hos[i * d + m] * wk[j * d + m];
                                }
                                acc += kv * q[j];
                            }
                            s[i] = acc * scale;
                        }
                        let m = s.iter().cloned().fold(f32::MIN, f32::max);
                        let ex: Vec<f32> = s.iter().map(|&v| (v - m).exp()).collect();
                        let sum: f32 = ex.iter().sum();
                        Ok(Val::V(ex.iter().map(|&v| v / sum).collect()))
                    }
                    "outer" => {
                        // [T,D] row-major: out[t,d] = a_t · b_d
                        let a = self.expr(&args[0])?.vec(args[0].ty.numel() as usize);
                        let b = self.expr(&args[1])?.vec(args[1].ty.numel() as usize);
                        let mut out = vec![0f32; a.len() * b.len()];
                        for (t, av) in a.iter().enumerate() {
                            for (d, bv) in b.iter().enumerate() {
                                out[t * b.len() + d] = av * bv;
                            }
                        }
                        Ok(Val::V(out))
                    }
                    "mse" => {
                        let x = self.expr(&args[0])?.vec(n);
                        let y = self.expr(&args[1])?.vec(n);
                        let m = x
                            .iter()
                            .zip(&y)
                            .map(|(a, b)| (a - b) * (a - b))
                            .sum::<f32>()
                            / n as f32;
                        Ok(Val::S(m as f64))
                    }
                    _ => diag(format!("eval: {name}"), 0, 0),
                }
            }
            TExpr::Grad { loss, wrt } => self.grad(loss, wrt),
            TExpr::Index(base, idxs) => {
                if base.ty.dims.len() == 1 && idxs.len() == 1 {
                    if let TIndex::Range(lo, hi) = idxs[0] {
                        let v = self.expr(base)?.vec(base.ty.numel() as usize);
                        return Ok(Val::V(v[lo as usize..hi as usize].to_vec()));
                    }
                    if let TIndex::Lit(i) = idxs[0] {
                        let v = self.expr(base)?.vec(base.ty.numel() as usize);
                        let i = i as usize;
                        if i >= v.len() {
                            return diag("eval: index out of bounds", 0, 0);
                        }
                        return Ok(Val::V(vec![v[i]]));
                    }
                }
                if base.ty.dims.len() == 2 && idxs.len() == 1 {
                    if let TIndex::Lit(row) = idxs[0] {
                        // param `w` is stored `[N, K]` where `K = dims[0], N = dims[1]`
                        let v_dim = base.ty.dims[0] as usize;
                        let d_dim = base.ty.dims[1] as usize;
                        let mut oh = vec![0.0f32; v_dim];
                        oh[row as usize] = 1.0;
                        let w = self.expr(base)?.vec(v_dim * d_dim);
                        let mut out = vec![0.0f32; d_dim];
                        for j in 0..d_dim {
                            let mut acc = 0.0f32;
                            for i in 0..v_dim {
                                acc += oh[i] * w[j * v_dim + i];
                            }
                            out[j] = acc;
                        }
                        return Ok(Val::V(out));
                    }
                }
                diag("eval: unsupported index form", 0, 0)
            }
            TExpr::Field(bx, f) => {
                if let TExpr::Ident(s) = &bx.e {
                    let key = format!("{s}.{f}");
                    return self.lookup(&key).ok_or(()).map_err(|_| Diag {
                        msg: format!("unbound state {key}"),
                        line: 0,
                        col: 0,
                    });
                }
                diag("eval: field access only on state blocks", 0, 0)
            }
            TExpr::Block(stmts, ret) => {
                if !self.in_grad {
                    self.env.push(HashMap::new());
                }
                for s in stmts {
                    if let TStmt::Let { name, expr } = s {
                        let v = self.expr(expr)?;
                        self.tape.insert(name.clone(), expr.clone());
                        self.tape_order.push(name.clone());
                        self.env.last_mut().unwrap().insert(name.clone(), v);
                    } else {
                        self.stmt(s)?;
                    }
                }
                let v = self.expr(ret)?;
                if !self.in_grad {
                    self.env.pop();
                }
                Ok(v)
            }
        }
    }

    /// CPU mirror of the lowerer's tape backward.
    fn grad(&mut self, loss: &Typed, wrt: &str) -> CResult<Val> {
        self.env.push(HashMap::new());
        // defs memoizes forward values by Typed pointer — entries from
        // earlier evals would skip this grad's forward walk entirely,
        // leaving the tape empty. Each grad re-evaluates its loss.
        self.defs.clear();
        self.tape.clear();
        self.tape_order.clear();
        self.tape_adj.clear();
        self.ng_memo.clear();
        self.ng_visiting.clear();
        self.grads.clear();
        self.in_grad = true;
        let terminal: Typed = match &loss.e {
            TExpr::Block(stmts, ret) => {
                for s in stmts {
                    if let TStmt::Let { name, expr } = s {
                        let v = self.expr(expr)?;
                        self.tape.insert(name.clone(), expr.clone());
                        self.tape_order.push(name.clone());
                        self.env.last_mut().unwrap().insert(name.clone(), v);
                    } else {
                        self.stmt(s)?;
                    }
                }
                (**ret).clone()
            }
            _ => loss.clone(),
        };
        match &terminal.e {
            TExpr::Call(name, args, _) if name == "mse" => {
                let n = args[0].ty.numel().max(1) as usize;
                let p = self.fwd(&args[0])?.vec(n);
                let t = self.fwd(&args[1])?.vec(n);
                let seed: Vec<f32> = p
                    .iter()
                    .zip(&t)
                    .map(|(a, b)| 2.0 * (a - b) / n as f32)
                    .collect();
                self.back(&args[0], &seed)?;
            }
            _ => return diag("grad: v1 losses must end in mse", 0, 0),
        }
        // shared lets form a DAG: the seed walk only accumulated
        // adjoints at tape boundaries — now each def walks exactly
        // once, in reverse definition order, with its merged adjoint.
        let order = std::mem::take(&mut self.tape_order);
        for name in order.iter().rev() {
            if let Some(adj) = self.tape_adj.remove(name) {
                if let Some(def) = self.tape.get(name).cloned() {
                    // defs is keyed by Typed pointer — the per-let `.cloned()`
                    // trees are dropped each iteration and the allocator
                    // reuses their addresses, so a stale entry from a
                    // previous def would be returned for a different node.
                    // Each def's subtree is an independent clone: nothing
                    // cached under it can be shared with the next def.
                    self.defs.clear();
                    self.back(&def, &adj)?;
                }
            }
        }
        if std::env::var("COYOTE_DEBUG_GRAD").is_ok() {
            eprintln!(
                "[grad {wrt}] tape_order={:?} tape_adj={:?} grads={:?}",
                order,
                self.tape_adj.keys().collect::<Vec<_>>(),
                self.grads.keys().collect::<Vec<_>>()
            );
        }
        let out = self.grads.get(wrt).cloned().ok_or(()).map_err(|_| Diag {
            msg: format!("grad: loss does not depend on {wrt}"),
            line: 0,
            col: 0,
        })?;
        self.in_grad = false;
        self.tape.clear();
        self.tape_order.clear();
        self.tape_adj.clear();
        self.ng_memo.clear();
        self.ng_visiting.clear();
        self.env.pop();
        Ok(out)
    }

    /// adjoint on a subtree; adj is a Vec matching e.ty ([N,K] storage
    /// for matrices — same convention as everything else).
    fn back(&mut self, e: &Typed, adj: &[f32]) -> CResult<()> {
        match &e.e {
            TExpr::Ident(s) => {
                if self.is_param(s).is_some() {
                    self.acc(s, adj.to_vec());
                } else if self.tape.contains_key(s) {
                    self.accum_tape_adj(s, adj);
                }
            }
            TExpr::Lit(_) | TExpr::Int(_) => {}
            TExpr::Unary(UnOp::Neg, a) => {
                let neg: Vec<f32> = adj.iter().map(|x| -x).collect();
                self.back(a, &neg)?;
            }
            TExpr::Unary(UnOp::Not, _) => return diag("back: `!` is host-stratum", 0, 0),
            TExpr::Bin(op, a, b) => match op {
                BinOp::Add => {
                    self.back(a, adj)?;
                    self.back(b, adj)?;
                }
                BinOp::Sub => {
                    self.back(a, adj)?;
                    let neg: Vec<f32> = adj.iter().map(|x| -x).collect();
                    self.back(b, &neg)?;
                }
                BinOp::Mul => {
                    let n = adj.len();
                    if self.needs_grad(a) {
                        let bv = self.fwd(b)?.vec(n);
                        let d: Vec<f32> = adj.iter().zip(&bv).map(|(x, y)| x * y).collect();
                        self.back(a, &d)?;
                    }
                    if self.needs_grad(b) {
                        let av = self.fwd(a)?.vec(n);
                        let d: Vec<f32> = adj.iter().zip(&av).map(|(x, y)| x * y).collect();
                        self.back(b, &d)?;
                    }
                }
                BinOp::Div => {
                    let n = adj.len();
                    if let TExpr::Lit(s) = b.e {
                        if self.needs_grad(a) {
                            let d: Vec<f32> = adj.iter().map(|x| x / s as f32).collect();
                            self.back(a, &d)?;
                        }
                    } else {
                        let bv = self.fwd(b)?.vec(n);
                        if self.needs_grad(a) {
                            let da: Vec<f32> = adj.iter().zip(&bv).map(|(d, y)| d / y).collect();
                            self.back(a, &da)?;
                        }
                        if self.needs_grad(b) {
                            let av = self.fwd(a)?.vec(n);
                            let db: Vec<f32> = adj
                                .iter()
                                .zip(&av)
                                .zip(&bv)
                                .map(|((d, x), y)| -(d * x) / (y * y))
                                .collect();
                            self.back(b, &db)?;
                        }
                    }
                }
                BinOp::MatMul => {
                    // state-field rhs: `s @ kv.v` contracts the field's
                    // T dim, `q @ kv.k.T` contracts its D dim. The field
                    // itself takes no grad (cache isn't a param) — the
                    // lhs adjoint is the same contraction with x/adj
                    // swapped against the [T,D] row-major storage.
                    let sf: Option<(String, bool)> = match &b.e {
                        TExpr::Field(bx, f) => match &bx.e {
                            TExpr::Ident(s) => Some((format!("{s}.{f}"), false)),
                            _ => None,
                        },
                        TExpr::Transpose(i) => match &i.e {
                            TExpr::Field(bx, f) => match &bx.e {
                                TExpr::Ident(s) => Some((format!("{s}.{f}"), true)),
                                _ => None,
                            },
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some((key, transposed)) = sf {
                        if self.needs_grad(a) {
                            let (t, d) = match &b.e {
                                TExpr::Field(..) => (b.ty.dims[0] as usize, b.ty.dims[1] as usize),
                                TExpr::Transpose(i) => {
                                    (i.ty.dims[0] as usize, i.ty.dims[1] as usize)
                                }
                                _ => unreachable!(),
                            };
                            let v = self
                                .lookup(&key)
                                .ok_or(())
                                .map_err(|_| Diag {
                                    msg: format!("unbound state {key}"),
                                    line: 0,
                                    col: 0,
                                })?
                                .vec(t * d);
                            // dx mirrors the forward rule with adj in
                            // x's seat: `x @ F` → dx[t]=Σ_d adj[d]·v[t,d];
                            // `x @ F.T` → dx[d]=Σ_t adj[t]·v[t,d].
                            // dx is x-shaped — a.ty.numel(), not adj.len().
                            let mut dx = vec![0f32; a.ty.numel().max(1) as usize];
                            if transposed {
                                for d2 in 0..d {
                                    let mut acc = 0f32;
                                    for t2 in 0..t {
                                        acc += adj[t2] * v[t2 * d + d2];
                                    }
                                    dx[d2] = acc;
                                }
                            } else {
                                for t2 in 0..t {
                                    let mut acc = 0f32;
                                    for d2 in 0..d {
                                        acc += adj[d2] * v[t2 * d + d2];
                                    }
                                    dx[t2] = acc;
                                }
                            }
                            self.back(a, &dx)?;
                        }
                        return Ok(());
                    }
                    // contraction dim is the last lhs dim — works for
                    // vector ([K]) and batched ([M,K]) operands. `m`
                    // batch rows share the same rhs weight.
                    let k = *a.ty.dims.last().unwrap_or(&1) as usize;
                    let m = if a.ty.dims.len() == 2 {
                        a.ty.dims[0] as usize
                    } else {
                        1
                    };
                    let nn = b.ty.dims[1] as usize;
                    let pname = match &b.e {
                        TExpr::Ident(s) => Some(s.clone()),
                        TExpr::Transpose(i) => match &i.e {
                            TExpr::Ident(s) => Some(s.clone()),
                            _ => None,
                        },
                        _ => None,
                    };
                    let xv = self.fwd(a)?.vec(m * k);
                    if self.needs_grad(a) {
                        // dx[br,i] = Σ_j adj[br,j] · w[j,i] — w in
                        // [N,K] storage, per batch row.
                        let w = self.fwd(b)?.vec(nn * k);
                        let mut dx = vec![0f32; m * k];
                        for br in 0..m {
                            for i in 0..k {
                                let mut acc = 0f32;
                                for j in 0..nn {
                                    acc += adj[br * nn + j] * w[j * k + i];
                                }
                                dx[br * k + i] = acc;
                            }
                        }
                        self.back(a, &dx)?;
                    }
                    if let Some(p) = pname {
                        if self.is_param(&p).is_some() {
                            let x = &xv;
                            // dW[j,i] = Σ_br adj[br,j] · x[br,i] —
                            // batch rows accumulate into the shared
                            // [N,K] weight.
                            let mut dw = vec![0f32; nn * k];
                            for j in 0..nn {
                                for i in 0..k {
                                    let mut acc = 0f32;
                                    for br in 0..m {
                                        acc += adj[br * nn + j] * x[br * k + i];
                                    }
                                    dw[j * k + i] = acc;
                                }
                            }
                            self.acc(&p, dw);
                        }
                    }
                }
                _ => {}
            },
            TExpr::Call(name, args, _) => {
                let x = &args[0];
                let n = adj.len();
                match name.as_str() {
                    "sigmoid" => {
                        let h = self.fwd(e)?.vec(n);
                        let dx: Vec<f32> =
                            adj.iter().zip(&h).map(|(d, h)| d * h * (1.0 - h)).collect();
                        self.back(x, &dx)?;
                    }
                    "tanh" => {
                        let t = self.fwd(e)?.vec(n);
                        let dx: Vec<f32> =
                            adj.iter().zip(&t).map(|(d, t)| d * (1.0 - t * t)).collect();
                        self.back(x, &dx)?;
                    }
                    "silu" => {
                        let xv = self.fwd(x)?.vec(n);
                        let dx: Vec<f32> = adj
                            .iter()
                            .zip(&xv)
                            .map(|(d, x)| {
                                let s = 1.0 / (1.0 + (-x).exp());
                                d * s * (1.0 + x * (1.0 - s))
                            })
                            .collect();
                        self.back(x, &dx)?;
                    }
                    "relu" => {
                        let xv = self.fwd(x)?.vec(n);
                        let dx: Vec<f32> = adj
                            .iter()
                            .zip(&xv)
                            .map(|(&d, &v)| if v > 0.0 { d } else { 0.0 })
                            .collect();
                        self.back(x, &dx)?;
                    }
                    "gelu" => {
                        let xv = self.fwd(x)?.vec(n);
                        let dx: Vec<f32> = adj
                            .iter()
                            .zip(&xv)
                            .map(|(&d, &v)| {
                                let a = 0.7978845608028654f32;
                                let b = 0.044715f32;
                                let u = a * (v + b * v * v * v);
                                let t = u.tanh();
                                let dg = 0.5 * (1.0 + t)
                                    + 0.5 * v * (1.0 - t * t) * a * (1.0 + 3.0 * b * v * v);
                                d * dg
                            })
                            .collect();
                        self.back(x, &dx)?;
                    }
                    "softmax" => {
                        let s = self.fwd(e)?.vec(n);
                        let dot: f32 = adj.iter().zip(&s).map(|(d, si)| d * si).sum();
                        let dx: Vec<f32> =
                            adj.iter().zip(&s).map(|(d, si)| si * (d - dot)).collect();
                        self.back(x, &dx)?;
                    }
                    "rsoftmax" => {
                        // per-row: dx_j = s_j·(adj_j − Σ_k adj_k·s_k)
                        let s = self.fwd(e)?.vec(n);
                        let (r, c) = (x.ty.dims[0] as usize, x.ty.dims[1] as usize);
                        let mut dx = vec![0f32; n];
                        for i in 0..r {
                            let mut dot = 0f32;
                            for j in 0..c {
                                dot += adj[i * c + j] * s[i * c + j];
                            }
                            for j in 0..c {
                                dx[i * c + j] = s[i * c + j] * (adj[i * c + j] - dot);
                            }
                        }
                        self.back(x, &dx)?;
                    }
                    "rmsnorm" => {
                        let xv = self.fwd(x)?.vec(n);
                        let wv = match &args[1].e {
                            TExpr::Ident(s) if self.lookup(s).is_none() => {
                                self.param_val(s)?.vec(n)
                            }
                            _ => self.fwd(&args[1])?.vec(n),
                        };
                        let ms = xv.iter().map(|v| v * v).sum::<f32>() / n as f32;
                        let r = (ms + 1e-5).sqrt().recip();
                        let xhat: Vec<f32> = xv.iter().map(|v| v * r).collect();
                        if let TExpr::Ident(wp) = &args[1].e {
                            if self.is_param(wp).is_some() {
                                let dw: Vec<f32> =
                                    adj.iter().zip(&xhat).map(|(d, xh)| d * xh).collect();
                                self.acc(wp, dw);
                            }
                        }
                        if self.needs_grad(x) {
                            let g: Vec<f32> = adj.iter().zip(&wv).map(|(d, w)| d * w).collect();
                            let mean_gx: f32 =
                                g.iter().zip(&xhat).map(|(gi, xh)| gi * xh).sum::<f32>() / n as f32;
                            let dx: Vec<f32> = g
                                .iter()
                                .zip(&xhat)
                                .map(|(gi, xh)| r * (gi - xh * mean_gx))
                                .collect();
                            self.back(x, &dx)?;
                        }
                    }
                    "concat" => {
                        let k1 = args[0].ty.dims[0] as usize;
                        if self.needs_grad(&args[0]) {
                            self.back(&args[0], &adj[..k1])?;
                        }
                        if self.needs_grad(&args[1]) {
                            self.back(&args[1], &adj[k1..])?;
                        }
                    }
                    "decide" => {
                        // softmax jacobian → pointer-head adjoints:
                        //   ds_i = p_i(adj_i − Σ adj·p); d_dot = ds·scale
                        //   dq = Σ d_dot_i·k_i ; dk_i = d_dot_i·q
                        //   dhq = dq@wq.T ; dwq = hq⊗dq
                        //   dhos_i = dk_i@wk.T ; dwk = Σ hos_i⊗dk_i
                        let d = args[0].ty.dims[0] as usize;
                        let k_ = args[1].ty.dims[0] as usize;
                        let p_ = args[2].ty.dims[1] as usize;
                        let pval = |i: usize, n2: usize, ev: &mut Self| -> CResult<Vec<f32>> {
                            match &args[i].e {
                                TExpr::Ident(s) if ev.lookup(s).is_none() => {
                                    Ok(ev.param_val(s)?.vec(n2))
                                }
                                _ => Ok(ev.fwd(&args[i])?.vec(n2)),
                            }
                        };
                        let hq = pval(0, d, self)?;
                        let hos = pval(1, k_ * d, self)?;
                        let wq = pval(2, d * p_, self)?;
                        let wk = pval(3, d * p_, self)?;
                        let pr = self.fwd(e)?.vec(k_);
                        let dot: f32 = adj.iter().zip(&pr).map(|(a, s)| a * s).sum();
                        let scale = 1.0 / (p_ as f32).sqrt();
                        // same storage convention as fwd: w*[j*d+m]
                        // is logical[d=m, p=j].
                        let mut q = vec![0f32; p_];
                        for j in 0..p_ {
                            for m in 0..d {
                                q[j] += hq[m] * wq[j * d + m];
                            }
                        }
                        let mut keys = vec![0f32; k_ * p_];
                        for i in 0..k_ {
                            for j in 0..p_ {
                                for m in 0..d {
                                    keys[i * p_ + j] += hos[i * d + m] * wk[j * d + m];
                                }
                            }
                        }
                        let mut dq = vec![0f32; p_];
                        let mut dk = vec![0f32; k_ * p_];
                        for i in 0..k_ {
                            let dd = pr[i] * (adj[i] - dot) * scale;
                            for j in 0..p_ {
                                dq[j] += dd * keys[i * p_ + j];
                                dk[i * p_ + j] = dd * q[j];
                            }
                        }
                        if self.needs_grad(&args[0]) {
                            let mut dhq = vec![0f32; d];
                            for m in 0..d {
                                for j in 0..p_ {
                                    dhq[m] += dq[j] * wq[j * d + m];
                                }
                            }
                            self.back(&args[0], &dhq)?;
                        }
                        if self.needs_grad(&args[1]) {
                            let mut dhos = vec![0f32; k_ * d];
                            for i in 0..k_ {
                                for m in 0..d {
                                    for j in 0..p_ {
                                        dhos[i * d + m] += dk[i * p_ + j] * wk[j * d + m];
                                    }
                                }
                            }
                            self.back(&args[1], &dhos)?;
                        }
                        if self.needs_grad(&args[2]) {
                            // param-grad layout follows the [P,D]
                            // storage of wq: grad[p*D+d] = dq[p]·hq[d].
                            let mut dwq = vec![0f32; d * p_];
                            for m in 0..d {
                                for j in 0..p_ {
                                    dwq[j * d + m] = hq[m] * dq[j];
                                }
                            }
                            self.back(&args[2], &dwq)?;
                        }
                        if self.needs_grad(&args[3]) {
                            let mut dwk = vec![0f32; d * p_];
                            for m in 0..d {
                                for j in 0..p_ {
                                    let mut acc = 0f32;
                                    for i in 0..k_ {
                                        acc += hos[i * d + m] * dk[i * p_ + j];
                                    }
                                    dwk[j * d + m] = acc;
                                }
                            }
                            self.back(&args[3], &dwk)?;
                        }
                    }
                    "gather" | "embed" => {
                        let synth = Typed {
                            e: TExpr::Bin(
                                BinOp::MatMul,
                                Box::new(args[1].clone()),
                                Box::new(args[0].clone()),
                            ),
                            ty: e.ty.clone(),
                        };
                        self.back(&synth, adj)?;
                    }
                    "mse" => {
                        let p = self.fwd(&args[0])?.vec(n);
                        let t = self.fwd(&args[1])?.vec(n);
                        let dx: Vec<f32> = p
                            .iter()
                            .zip(&t)
                            .map(|(a, b)| 2.0 * (a - b) / n as f32)
                            .collect();
                        self.back(&args[0], &dx)?;
                    }
                    _ => return diag(format!("eval grad: no rule for {name}"), 0, 0),
                }
            }
            TExpr::Transpose(inner) => {
                if self.needs_grad(inner) {
                    let (r, c) = (inner.ty.dims[0] as usize, inner.ty.dims[1] as usize);
                    let mut dt = vec![0.0f32; r * c];
                    for i in 0..r {
                        for j in 0..c {
                            dt[i * c + j] = adj[j * r + i];
                        }
                    }
                    self.back(inner, &dt)?;
                }
            }
            TExpr::Index(base, idxs) => {
                if self.needs_grad(base) && base.ty.dims.len() == 1 && idxs.len() == 1 {
                    if let TIndex::Range(lo, hi) = idxs[0] {
                        let k = base.ty.dims[0] as usize;
                        let mut dx = vec![0.0f32; k];
                        dx[lo as usize..hi as usize].copy_from_slice(adj);
                        self.back(base, &dx)?;
                    }
                }
            }
            TExpr::Block(_stmts, ret) => {
                self.back(ret, adj)?;
            }
            TExpr::Grad { .. } | TExpr::Field(..) => {
                return diag("eval grad: unsupported node", 0, 0)
            }
        }
        Ok(())
    }

    /// accumulate an adjoint contribution for a tape-bound name —
    /// consumers merge here; the reverse-order drain walks the def once.
    fn accum_tape_adj(&mut self, name: &str, adj: &[f32]) {
        match self.tape_adj.get(name) {
            None => {
                self.tape_adj.insert(name.to_string(), adj.to_vec());
            }
            Some(prev) => {
                let sum: Vec<f32> = prev.iter().zip(adj).map(|(a, b)| a + b).collect();
                self.tape_adj.insert(name.to_string(), sum);
            }
        }
    }

    fn acc(&mut self, name: &str, dw: Vec<f32>) {
        match self.grads.get(name) {
            None => {
                self.grads.insert(name.to_string(), Val::V(dw));
            }
            Some(Val::V(prev)) => {
                let sum: Vec<f32> = prev.iter().zip(&dw).map(|(a, b)| a + b).collect();
                self.grads.insert(name.to_string(), Val::V(sum));
            }
            _ => {}
        }
    }

    fn needs_grad(&mut self, e: &Typed) -> bool {
        self.needs_grad_d(e, 0)
    }
    fn needs_grad_d(&mut self, e: &Typed, depth: usize) -> bool {
        // tape defs are acyclic — the guard only bounds pathological
        // inputs; 32 truncated deep transformer paths and dropped grads.
        if depth > 100_000 {
            return false;
        }
        if std::env::var("COYOTE_DEBUG_NG").is_ok() && depth > 0 && depth % 500 == 0 {
            let tag = match &e.e {
                TExpr::Ident(s) => format!("Ident({s})"),
                TExpr::Call(n, ..) => format!("Call({n})"),
                TExpr::Bin(op, ..) => format!("Bin({op:?})"),
                TExpr::Block(..) => "Block".into(),
                _ => "other".into(),
            };
            eprintln!("[ng depth {depth}] {tag}");
        }
        match &e.e {
            TExpr::Ident(s) => {
                if self.is_param(s).is_some() {
                    return true;
                }
                if self.ng_memo.get(s).copied().unwrap_or(false) {
                    return true;
                }
                if !self.ng_visiting.insert(s.clone()) {
                    return false;
                }
                let def = self.tape.get(s).cloned();
                let r = def
                    .map(|t| self.needs_grad_d(&t, depth + 1))
                    .unwrap_or(false);
                self.ng_visiting.remove(s);
                if r {
                    self.ng_memo.insert(s.clone(), true);
                }
                r
            }
            TExpr::Unary(_, a) | TExpr::Transpose(a) => self.needs_grad_d(a, depth + 1),
            TExpr::Bin(_, a, b) => {
                self.needs_grad_d(a, depth + 1) || self.needs_grad_d(b, depth + 1)
            }
            TExpr::Call(_, args, named) => {
                args.iter().any(|a| self.needs_grad_d(a, depth + 1))
                    || named.iter().any(|(_, a)| self.needs_grad_d(a, depth + 1))
            }
            TExpr::Index(a, _) | TExpr::Field(a, _) => self.needs_grad_d(a, depth + 1),
            TExpr::Block(stmts, ret) => {
                stmts.iter().any(|s| match s {
                    TStmt::Let { expr, .. } => self.needs_grad_d(expr, depth + 1),
                    TStmt::Assign { expr, .. } => self.needs_grad_d(expr, depth + 1),
                    TStmt::ParamUpdate { grad, .. } | TStmt::AdamUpdate { grad, .. } => {
                        self.needs_grad_d(grad, depth + 1)
                    }
                    TStmt::StateUpdate { expr, .. } => self.needs_grad_d(expr, depth + 1),
                    TStmt::Swap { .. } => false,
                    TStmt::Expr(t) => self.needs_grad_d(t, depth + 1),
                }) || self.needs_grad_d(ret, depth + 1)
            }
            TExpr::Grad { .. } => false,
            _ => false,
        }
    }

    fn stmt(&mut self, s: &TStmt) -> CResult<()> {
        match s {
            TStmt::Let { name, expr } => {
                let v = self.expr(expr)?;
                self.env.last_mut().unwrap().insert(name.clone(), v);
            }
            TStmt::ParamUpdate { param, scale, grad } => {
                if let TExpr::Grad { loss, wrt } = &grad.e {
                    let g = self.grad(loss, wrt)?.vec(grad.ty.numel() as usize);
                    let cur = self.lookup(param).unwrap_or(Val::S(0.0)).vec(g.len());
                    let nv: Vec<f32> = cur
                        .iter()
                        .zip(&g)
                        .map(|(w, d)| w + (*scale as f32) * d)
                        .collect();
                    if let Some(e) = self.updates.iter_mut().find(|(p, _)| p == param) {
                        e.1 = nv.clone();
                    } else {
                        self.updates.push((param.clone(), nv.clone()));
                    }
                    self.env
                        .last_mut()
                        .unwrap()
                        .insert(param.clone(), Val::V(nv));
                    // param value changed — every memoized forward
                    // value computed under the old weights is stale.
                    self.defs.clear();
                }
            }
            TStmt::AdamUpdate { param, grad, .. } => {
                if let TExpr::Grad { loss, wrt } = &grad.e {
                    // Record the raw gradient `g` into `updates`; the driver's
                    // Adam moment loop (`adam_step`) updates `w`, `m`, `v` across steps.
                    let g = self.grad(loss, wrt)?.vec(grad.ty.numel() as usize);
                    if std::env::var("COYOTE_DEBUG_GRAD").is_ok() {
                        let n2: f32 = g.iter().map(|v| v * v).sum();
                        let mx: f32 = g.iter().fold(0f32, |a, &b| a.max(b.abs()));
                        eprintln!("[adam {param}] |g|={:.6} max={:.6}", n2.sqrt(), mx);
                    }
                    if let Some(e) = self.updates.iter_mut().find(|(p, _)| p == param) {
                        e.1 = g;
                    } else {
                        self.updates.push((param.clone(), g));
                    }
                }
            }
            TStmt::Assign { name, op, expr } => {
                let cur = self.lookup(name).unwrap_or(Val::S(0.0));
                let v = self.expr(expr)?;
                let nv = match op {
                    AssignOp::Set => v,
                    // `^=` — bitwise xor on the f32 bit pattern. Self-inverse
                    // and exact: the reversible update primitive.
                    AssignOp::Xor => {
                        let (cn, vn) = match (&cur, &v) {
                            (Val::V(c), _) => (c.len(), v.vec(c.len())),
                            (Val::S(_), Val::V(x)) => (x.len(), v.vec(x.len())),
                            _ => (1, v.vec(1)),
                        };
                        let c = cur.vec(cn);
                        Val::V(
                            c.iter()
                                .zip(&vn)
                                .map(|(&a, &b)| f32::from_bits(a.to_bits() ^ b.to_bits()))
                                .collect(),
                        )
                    }
                    AssignOp::Add | AssignOp::Sub | AssignOp::Mul | AssignOp::Div => {
                        let (cn, vn) = match (&cur, &v) {
                            (Val::V(c), _) => (c.len(), v.vec(c.len())),
                            (Val::S(_), Val::V(x)) => (x.len(), v.vec(x.len())),
                            _ => (1, v.vec(1)),
                        };
                        let c = cur.vec(cn);
                        let f: fn(f32, f32) -> f32 = match op {
                            AssignOp::Add => |a, b| a + b,
                            AssignOp::Sub => |a, b| a - b,
                            AssignOp::Mul => |a, b| a * b,
                            _ => |a, b| a / b,
                        };
                        Val::V(c.iter().zip(&vn).map(|(&a, &b)| f(a, b)).collect())
                    }
                };
                // record trainable updates for the feedback loop
                if self.is_param(name).is_some() {
                    if let Val::V(up) = &nv {
                        if let Some(e) = self.updates.iter_mut().find(|(p, _)| p == name) {
                            e.1 = up.clone();
                        } else {
                            self.updates.push((name.clone(), up.clone()));
                        }
                    }
                }
                self.env.last_mut().unwrap().insert(name.clone(), nv);
            }
            TStmt::StateUpdate { key, port, expr } => {
                let v = self.expr(expr)?;
                if let Val::V(up) = &v {
                    if let Some(e) = self.updates.iter_mut().find(|(p, _)| p == port) {
                        e.1 = up.clone();
                    } else {
                        self.updates.push((port.clone(), up.clone()));
                    }
                }
                self.env.last_mut().unwrap().insert(key.clone(), v);
            }
            TStmt::Swap { left, right } => {
                let a = self.lookup(left);
                let b = self.lookup(right);
                if let Some(v) = b {
                    self.env.last_mut().unwrap().insert(left.clone(), v);
                }
                if let Some(v) = a {
                    self.env.last_mut().unwrap().insert(right.clone(), v);
                }
            }
            TStmt::Expr(e) => {
                self.expr(e)?;
            }
        }
        Ok(())
    }
}
