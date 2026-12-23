//! Typechecker + monomorphizer.
//!
//! Walks `main`, binds generic dims at each callsite, inlines user-fn calls
//! into `TExpr::Block`s, and produces a fully concrete `TProgram` — every
//! tensor type resolved to literal dims. This is where shape mismatches die.

use crate::ast::*;
use crate::{diag, CResult, Diag};
use std::collections::HashMap;

/// Concrete type: dtype + literal dims.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CTy {
    pub dt: DType,
    pub dims: Vec<i64>,
}

impl CTy {
    pub fn scalar(dt: DType) -> Self {
        Self { dt, dims: vec![] }
    }
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }
    pub fn numel(&self) -> i64 {
        self.dims.iter().product()
    }
    pub fn show(&self) -> String {
        if self.dims.is_empty() {
            format!("{:?}", self.dt).to_lowercase()
        } else {
            format!(
                "{:?}[{}]",
                self.dt,
                self.dims
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
            .to_lowercase()
        }
    }
}

#[derive(Debug, Clone)]
pub enum TIndex {
    Lit(i64),
    Range(i64, i64),
}

#[derive(Debug, Clone)]
pub enum TExpr {
    Lit(f64),
    Int(i64),
    Ident(String),
    Unary(UnOp, Box<Typed>),
    Bin(BinOp, Box<Typed>, Box<Typed>),
    Transpose(Box<Typed>),
    /// builtins only — user fns are inlined into `Block`.
    Call(String, Vec<Typed>, Vec<(String, Typed)>),
    Index(Box<Typed>, Vec<TIndex>),
    Field(Box<Typed>, String),
    /// inlined user-fn body.
    Block(Vec<TStmt>, Box<Typed>),
    /// `grad(loss_expr, wrt_param)` — reverse-mode AD target.
    Grad {
        loss: Box<Typed>,
        wrt: String,
    },
}

#[derive(Debug, Clone)]
pub struct Typed {
    pub e: TExpr,
    pub ty: CTy,
}

#[derive(Debug, Clone)]
pub enum TStmt {
    Let {
        name: String,
        expr: Typed,
    },
    Assign {
        name: String,
        op: AssignOp,
        expr: Typed,
    },
    /// `w op= s * grad(loss, w)` — the SGD step, folded: the seed is
    /// pre-scaled so the update lowers to a single packed add.
    ParamUpdate {
        param: String,
        scale: f64,
        grad: Typed,
    },
    /// `adam(w, grad(loss, w), lr)` — Adam moment update over on-chip grad.
    AdamUpdate {
        param: String,
        lr: f64,
        grad: Typed,
    },
    /// `kv.k = e` / `kv.k += e` / `kv.k[pos] = e` — a state field takes
    /// a new value; the result becomes an output the host feeds back.
    /// `key` is `kv.k`, `port` the mil arg `kv_k`.
    StateUpdate {
        key: String,
        port: String,
        expr: Typed,
    },
    /// `x <=> y` — exchange two bound names. Self-inverse; the
    /// reversible swap primitive. Only reachable on `rev fn` bodies
    /// (revck) or tensor fns that opt into it.
    Swap {
        left: String,
        right: String,
    },
    Expr(Typed),
}

#[derive(Debug, Clone)]
pub struct TParam {
    pub name: String,
    pub qual: Qual,
    pub ty: CTy,
    /// `@ "file.safetensors::tensor"` source, if declared
    pub src: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TProgram {
    pub ios: Vec<(String, IoDir, CTy)>,
    pub params: Vec<TParam>,
    pub invariants: Vec<String>,
    pub caps: Vec<String>,
    pub provenance: Vec<(String, String)>,
    /// main arg name → io port name, in signature order.
    pub arg_ports: Vec<(String, String)>,
    /// typed body of `main`, all calls inlined.
    pub body: Vec<TStmt>,
    pub ret: Typed,
    /// state fields as runtime tensors: (key `kv.k`, port `kv_k`, ty)
    pub states: Vec<(String, String, CTy)>,
    /// compute stratum this program lowers to.
    pub target: crate::ast::Target,
    /// execution site — `Local` runs here, `Mesh`/`Pcc` dispatch over
    /// the treaty wire to a registered site backend.
    pub site: crate::ast::Site,
}

type Env = HashMap<String, CTy>;
/// a generic binding — a `Dim::Name` binds a literal dim; a dtype
/// param (`fn f<D>`) binds a concrete dtype. Both ride the same map
/// and the same callsite unification.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Gen {
    Dim(i64),
    Dt(DType),
}

type Dims = HashMap<String, Gen>;

const MAX_TENSOR_LOOP_TRIPS: i64 = 65_536;

fn is_cmp(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge
    )
}

/// Compile-time numeric evaluation that also follows constant `let` bindings.
/// Used for `let n = 4; for i in 0..n { ... }` unrolling.
fn const_num_let(
    e: &Sp<Expr>,
    dims: &Dims,
    letmap: &HashMap<String, Sp<Expr>>,
) -> CResult<f64> {
    const_num_let_depth(e, dims, letmap, 0)
}

fn const_num_let_depth(
    e: &Sp<Expr>,
    dims: &Dims,
    letmap: &HashMap<String, Sp<Expr>>,
    depth: usize,
) -> CResult<f64> {
    if depth > 32 {
        return diag("constant `let` chain too deep", e.line, e.col);
    }
    match &e.v {
        Expr::Lit(f) => Ok(*f),
        Expr::Int(n) => Ok(*n as f64),
        Expr::Ident(s) => match dims.get(s) {
            Some(Gen::Dim(v)) => Ok(*v as f64),
            _ => match letmap.get(s) {
                Some(d) => const_num_let_depth(d, dims, letmap, depth + 1),
                None => diag(format!("`{s}` is not a compile-time constant"), e.line, e.col),
            },
        },
        Expr::Unary(UnOp::Neg, a) => Ok(-const_num_let_depth(a, dims, letmap, depth + 1)?),
        Expr::Unary(UnOp::Not, _) => diag("`!` is not a numeric expression", e.line, e.col),
        Expr::Bin(op, a, b) => {
            let x = const_num_let_depth(a, dims, letmap, depth + 1)?;
            let y = const_num_let_depth(b, dims, letmap, depth + 1)?;
            match op {
                BinOp::Add => Ok(x + y),
                BinOp::Sub => Ok(x - y),
                BinOp::Mul => Ok(x * y),
                BinOp::Div if y != 0.0 => Ok(x / y),
                BinOp::Div => diag("constant division by zero", e.line, e.col),
                BinOp::Mod if y != 0.0 => Ok(x % y),
                BinOp::Mod => diag("constant modulo by zero", e.line, e.col),
                _ => diag("not a constant numeric expression", e.line, e.col),
            }
        }
        _ => diag(
            "not a compile-time constant expression",
            e.line,
            e.col,
        ),
    }
}

/// Compile-time numeric evaluation for tensor control flow: literals,
/// generic dims, unary minus, and integer/float arithmetic. Anything
/// that depends on runtime data fails closed.
fn const_num(e: &Sp<Expr>, dims: &Dims) -> CResult<f64> {
    match &e.v {
        Expr::Lit(f) => Ok(*f),
        Expr::Int(n) => Ok(*n as f64),
        Expr::Ident(s) => match dims.get(s) {
            Some(Gen::Dim(v)) => Ok(*v as f64),
            _ => diag(
                format!("`{s}` is not a compile-time constant"),
                e.line,
                e.col,
            ),
        },
        Expr::Unary(UnOp::Neg, a) => Ok(-const_num(a, dims)?),
        Expr::Unary(UnOp::Not, _) => diag("`!` is not a numeric expression", e.line, e.col),
        Expr::Bin(op, a, b) => {
            let x = const_num(a, dims)?;
            let y = const_num(b, dims)?;
            match op {
                BinOp::Add => Ok(x + y),
                BinOp::Sub => Ok(x - y),
                BinOp::Mul => Ok(x * y),
                BinOp::Div => {
                    if y == 0.0 {
                        diag("constant division by zero", e.line, e.col)
                    } else {
                        Ok(x / y)
                    }
                }
                BinOp::Mod => {
                    if y == 0.0 {
                        diag("constant modulo by zero", e.line, e.col)
                    } else {
                        Ok(x % y)
                    }
                }
                _ => diag(
                    "expected a compile-time numeric expression",
                    e.line,
                    e.col,
                ),
            }
        }
        _ => diag(
            "expected a compile-time constant expression",
            e.line,
            e.col,
        ),
    }
}

/// Compile-time boolean evaluation for `if`/`fi` conditions.
fn const_bool(e: &Sp<Expr>, dims: &Dims) -> CResult<bool> {
    match &e.v {
        Expr::Bool(b) => Ok(*b),
        Expr::Unary(UnOp::Not, a) => Ok(!const_bool(a, dims)?),
        Expr::Bin(BinOp::And, a, b) => Ok(const_bool(a, dims)? && const_bool(b, dims)?),
        Expr::Bin(BinOp::Or, a, b) => Ok(const_bool(a, dims)? || const_bool(b, dims)?),
        Expr::Bin(op, a, b) if is_cmp(*op) => {
            let x = const_num(a, dims)?;
            let y = const_num(b, dims)?;
            Ok(match op {
                BinOp::Eq => x == y,
                BinOp::Ne => x != y,
                BinOp::Lt => x < y,
                BinOp::Gt => x > y,
                BinOp::Le => x <= y,
                BinOp::Ge => x >= y,
                _ => unreachable!(),
            })
        }
        _ => match const_num(e, dims) {
            Ok(n) => Ok(n != 0.0),
            Err(_) => diag(
                "condition must be a compile-time constant for this tensor `if`/`fi` folding path; runtime tensor conditions use the select path",
                e.line,
                e.col,
            ),
        },
    }
}

/// Substitute a loop variable in an expression (used for constant-bound
/// tensor `for` unrolling).
fn subst_expr(e: &Sp<Expr>, var: &str, repl: &Sp<Expr>) -> Sp<Expr> {
    let v = match &e.v {
        Expr::Ident(s) if s == var => repl.v.clone(),
        Expr::VecLit(xs) => Expr::VecLit(xs.iter().map(|x| subst_expr(x, var, repl)).collect()),
        Expr::MapLit(xs) => Expr::MapLit(
            xs.iter()
                .map(|(k, v)| (subst_expr(k, var, repl), subst_expr(v, var, repl)))
                .collect(),
        ),
        Expr::StructLit(name, fs) => Expr::StructLit(
            name.clone(),
            fs.iter()
                .map(|(n, x)| (n.clone(), subst_expr(x, var, repl)))
                .collect(),
        ),
        Expr::Unary(op, a) => Expr::Unary(*op, Box::new(subst_expr(a, var, repl))),
        Expr::Bin(op, a, b) => Expr::Bin(
            *op,
            Box::new(subst_expr(a, var, repl)),
            Box::new(subst_expr(b, var, repl)),
        ),
        Expr::Transpose(a) => Expr::Transpose(Box::new(subst_expr(a, var, repl))),
        Expr::Call(n, pos, named) => Expr::Call(
            n.clone(),
            pos.iter().map(|a| subst_expr(a, var, repl)).collect(),
            named
                .iter()
                .map(|(k, a)| (k.clone(), subst_expr(a, var, repl)))
                .collect(),
        ),
        Expr::Uncall(n, pos) => {
            Expr::Uncall(n.clone(), pos.iter().map(|a| subst_expr(a, var, repl)).collect())
        }
        Expr::Index(base, idxs) => Expr::Index(
            Box::new(subst_expr(base, var, repl)),
            idxs.iter()
                .map(|ix| {
                    let iv = match &ix.v {
                        Index::Expr(x) => Index::Expr(subst_expr(x, var, repl)),
                        Index::Range(lo, hi) => Index::Range(
                            lo.as_ref().map(|x| Box::new(subst_expr(x, var, repl))),
                            hi.as_ref().map(|x| Box::new(subst_expr(x, var, repl))),
                        ),
                    };
                    sp(iv, ix.line, ix.col)
                })
                .collect(),
        ),
        Expr::Field(base, f) => {
            Expr::Field(Box::new(subst_expr(base, var, repl)), f.clone())
        }
        Expr::Try(a) => Expr::Try(Box::new(subst_expr(a, var, repl))),
        other => other.clone(),
    };
    sp(v, e.line, e.col)
}

fn subst_stmt(s: &Sp<Stmt>, var: &str, repl: &Sp<Expr>) -> Sp<Stmt> {
    let v = match &s.v {
        Stmt::Let { name, hty, ty, mutable, expr } => Stmt::Let {
            name: name.clone(),
            hty: hty.clone(),
            ty: ty.clone(),
            mutable: *mutable,
            expr: subst_expr(expr, var, repl),
        },
        Stmt::Assign { name, op, expr } => Stmt::Assign {
            name: name.clone(),
            op: *op,
            expr: subst_expr(expr, var, repl),
        },
        Stmt::Store { target, op, expr } => Stmt::Store {
            target: subst_expr(target, var, repl),
            op: *op,
            expr: subst_expr(expr, var, repl),
        },
        Stmt::If { cond, then, els } => Stmt::If {
            cond: subst_expr(cond, var, repl),
            then: then.iter().map(|x| subst_stmt(x, var, repl)).collect(),
            els: els.iter().map(|x| subst_stmt(x, var, repl)).collect(),
        },
        Stmt::RevIf { test, assertion, then, els } => Stmt::RevIf {
            test: subst_expr(test, var, repl),
            assertion: subst_expr(assertion, var, repl),
            then: then.iter().map(|x| subst_stmt(x, var, repl)).collect(),
            els: els.iter().map(|x| subst_stmt(x, var, repl)).collect(),
        },
        Stmt::Swap { left, right } => Stmt::Swap {
            left: subst_expr(left, var, repl),
            right: subst_expr(right, var, repl),
        },
        Stmt::Uncall { name, args } => Stmt::Uncall {
            name: name.clone(),
            args: args.iter().map(|x| subst_expr(x, var, repl)).collect(),
        },
        Stmt::Match { expr, arms } => Stmt::Match {
            expr: subst_expr(expr, var, repl),
            arms: arms
                .iter()
                .map(|(p, body)| {
                    let nb = if let Pat::Variant { binds, .. } = p {
                        if binds.iter().any(|b| b.v == var) {
                            body.clone()
                        } else {
                            body.iter().map(|x| subst_stmt(x, var, repl)).collect()
                        }
                    } else {
                        body.iter().map(|x| subst_stmt(x, var, repl)).collect()
                    };
                    (p.clone(), nb)
                })
                .collect(),
        },
        Stmt::While { cond, body } => Stmt::While {
            cond: subst_expr(cond, var, repl),
            body: body.iter().map(|x| subst_stmt(x, var, repl)).collect(),
        },
        Stmt::For { var: fv, lo, hi, body } => {
            if fv.v == var {
                Stmt::For {
                    var: fv.clone(),
                    lo: lo.clone(),
                    hi: hi.clone(),
                    body: body.clone(),
                }
            } else {
                Stmt::For {
                    var: fv.clone(),
                    lo: subst_expr(lo, var, repl),
                    hi: subst_expr(hi, var, repl),
                    body: body.iter().map(|x| subst_stmt(x, var, repl)).collect(),
                }
            }
        }
        Stmt::Return(e) => Stmt::Return(e.as_ref().map(|x| subst_expr(x, var, repl))),
        Stmt::Expr(e) => Stmt::Expr(subst_expr(e, var, repl)),
        Stmt::Break => Stmt::Break,
        Stmt::Continue => Stmt::Continue,
    };
    sp(v, s.line, s.col)
}

pub(crate) struct Ck {
    pub(crate) fns: HashMap<String, Sp<Fn>>,
    pub(crate) params: HashMap<String, (Qual, Ty, Option<String>)>,
    pub(crate) states: HashMap<String, Vec<(String, Ty)>>,
    pub(crate) ios: Vec<(String, IoDir, CTy)>,
    /// (state, field) pairs the current body actually touches — a
    /// `state` decl is a spec; each program that references it gets
    /// its own instance (a per-layer KV cache, not a shared one).
    pub(crate) used_states: std::collections::HashSet<(String, String)>,
}

fn bind_dim(dims: &mut Dims, d: &Dim, v: i64, l: usize, c: usize) -> CResult<()> {
    match d {
        Dim::Lit(n) => {
            if *n != v {
                diag(format!("dim mismatch: expected {n}, found {v}"), l, c)
            } else {
                Ok(())
            }
        }
        Dim::Name(s) => {
            match dims.get(s) {
                Some(Gen::Dim(prev)) if *prev != v => {
                    return diag(format!("dim {s} bound to both {prev} and {v}"), l, c);
                }
                Some(Gen::Dt(_)) => {
                    return diag(format!("{s} is a dtype param, not a dim"), l, c);
                }
                Some(Gen::Dim(_)) => {}
                None => {
                    dims.insert(s.clone(), Gen::Dim(v));
                }
            }
            Ok(())
        }
    }
}

fn resolve_ty(dims: &Dims, ty: &Ty, l: usize, c: usize) -> CResult<CTy> {
    let dt = match &ty.dt_var {
        Some(v) => match dims.get(v) {
            Some(Gen::Dt(d)) => *d,
            Some(Gen::Dim(_)) => {
                return diag(format!("{v} is a dim param, not a dtype"), l, c);
            }
            None => return diag(format!("unbound dtype param {v}"), l, c),
        },
        None => ty.dt,
    };
    let mut out = Vec::new();
    for d in &ty.dims {
        match d {
            Dim::Lit(n) => out.push(*n),
            Dim::Name(s) => match dims.get(s) {
                Some(Gen::Dim(v)) => out.push(*v),
                Some(Gen::Dt(_)) => return diag(format!("{s} is a dtype param, not a dim"), l, c),
                None => {
                    return diag(format!("unbound dim {s}"), l, c);
                }
            },
        }
    }
    Ok(CTy { dt, dims: out })
}

/// unify a declared (possibly generic) arg type with a concrete arg type.
fn unify(dims: &mut Dims, decl: &Ty, act: &CTy, l: usize, c: usize) -> CResult<()> {
    if decl.dims.len() != act.dims.len() {
        return diag(
            format!(
                "rank mismatch: declared {:?}[{}] vs actual {}",
                decl.dt,
                decl.dims.len(),
                act.show()
            ),
            l,
            c,
        );
    }
    for (d, &v) in decl.dims.iter().zip(&act.dims) {
        bind_dim(dims, d, v, l, c)?;
    }
    // dtype param — `fn f<D>(x: D[64])` — binds like a dim would.
    if let Some(v) = &decl.dt_var {
        match dims.get(v) {
            Some(Gen::Dt(d)) if *d != act.dt => {
                return diag(
                    format!("dtype param {v} bound to both {d:?} and {:?}", act.dt),
                    l,
                    c,
                );
            }
            Some(Gen::Dim(_)) => {
                return diag(format!("{v} is a dim param, not a dtype"), l, c);
            }
            Some(Gen::Dt(_)) => {}
            None => {
                dims.insert(v.clone(), Gen::Dt(act.dt));
            }
        }
    }
    Ok(())
}

fn is_numeric(dt: DType) -> bool {
    matches!(dt, DType::F16 | DType::F32 | DType::I32 | DType::I64 | DType::Q4)
}

impl Ck {
    fn expr(
        &mut self,
        e: &Sp<Expr>,
        env: &mut Env,
        dims: &mut Dims,
        depth: usize,
    ) -> CResult<Typed> {
        if depth > 64 {
            return diag(
                "inlining depth exceeded — recursive fns are not supported",
                e.line,
                e.col,
            );
        }
        let (l, c) = (e.line, e.col);
        match &e.v {
            Expr::Try(_) => diag("`?` is host-stratum only — not a tensor op", l, c),
            Expr::Uncall(name, pos) => {
                let inv = self.resolve_inverse_name(name, l, c)?;
                self.call(&inv, pos, &[], env, dims, depth, l, c)
            }
            Expr::Lit(f) => Ok(Typed {
                e: TExpr::Lit(*f),
                ty: CTy::scalar(DType::F32),
            }),
            Expr::Int(n) => Ok(Typed {
                e: TExpr::Int(*n),
                ty: CTy::scalar(DType::I32),
            }),
            Expr::Bool(b) => Ok(Typed {
                e: TExpr::Int(i64::from(*b)),
                ty: CTy::scalar(DType::I32),
            }),
            Expr::Str(_)
            | Expr::VecLit(_)
            | Expr::MapLit(_)
            | Expr::StructLit(..) => diag("host-stratum value — belongs inside `host fn`", l, c),
            Expr::Ident(s) => {
                if let Some(ty) = env.get(s) {
                    Ok(Typed {
                        e: TExpr::Ident(s.clone()),
                        ty: ty.clone(),
                    })
                } else if let Some((_, ty, _)) = self.params.get(s) {
                    Ok(Typed {
                        e: TExpr::Ident(s.clone()),
                        ty: resolve_ty(dims, ty, l, c)?,
                    })
                } else {
                    diag(format!("unknown name {s:?}"), l, c)
                }
            }
            Expr::Unary(op, a) => {
                let a = self.expr(a, env, dims, depth)?;
                if !is_numeric(a.ty.dt) {
                    return diag("unary op on non-numeric", l, c);
                }
                // Boolean `!` is a real tensor/scalar op: it produces 0/1
                // with the operand's shape. The host stratum has its own
                // implementation; this keeps tensor control flow runtime.
                let ty = if *op == UnOp::Not {
                    CTy {
                        dt: DType::I32,
                        dims: a.ty.dims.clone(),
                    }
                } else {
                    a.ty.clone()
                };
                Ok(Typed {
                    e: TExpr::Unary(*op, Box::new(a)),
                    ty,
                })
            }
            Expr::Bin(op, a_ast, b_ast) => {
                if is_cmp(*op) {
                    // Compile-time comparisons fold to an integer constant.
                    if let Ok(b) = const_bool(e, dims) {
                        return Ok(Typed {
                            e: TExpr::Int(i64::from(b)),
                            ty: CTy::scalar(DType::I32),
                        });
                    }
                    let a = self.expr(a_ast, env, dims, depth)?;
                    let b = self.expr(b_ast, env, dims, depth)?;
                    let shape = self.elementwise_ty(&a.ty, &b.ty, l, c)?;
                    return Ok(Typed {
                        e: TExpr::Bin(*op, Box::new(a), Box::new(b)),
                        ty: CTy {
                            dt: DType::I32,
                            dims: shape.dims,
                        },
                    });
                }
                let a = self.expr(a_ast, env, dims, depth)?;
                let b = self.expr(b_ast, env, dims, depth)?;
                let ty = match op {
                    BinOp::MatMul => self.matmul_ty(&a.ty, &b.ty, l, c)?,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                        self.elementwise_ty(&a.ty, &b.ty, l, c)?
                    }
                    BinOp::And | BinOp::Or => {
                        let shape = self.elementwise_ty(&a.ty, &b.ty, l, c)?;
                        CTy {
                            dt: DType::I32,
                            dims: shape.dims,
                        }
                    }
                    BinOp::Mod => {
                        return diag("host-stratum operator — belongs inside `host fn`", l, c)
                    }
                    _ => unreachable!(),
                };
                Ok(Typed {
                    e: TExpr::Bin(*op, Box::new(a), Box::new(b)),
                    ty,
                })
            }
            Expr::Transpose(a) => {
                let a = self.expr(a, env, dims, depth)?;
                if a.ty.dims.len() != 2 {
                    return diag(format!(".T requires rank-2, found {}", a.ty.show()), l, c);
                }
                let ty = CTy {
                    dt: a.ty.dt,
                    dims: vec![a.ty.dims[1], a.ty.dims[0]],
                };
                Ok(Typed {
                    e: TExpr::Transpose(Box::new(a)),
                    ty,
                })
            }
            Expr::Call(name, pos, named) => self.call(name, pos, named, env, dims, depth, l, c),
            Expr::Index(base, idxs) => {
                let base = self.expr(base, env, dims, depth)?;
                if idxs.len() > base.ty.dims.len() {
                    return diag("too many indices", l, c);
                }
                // `w[pos]` where `w: [V, D]` and `pos: f16[V]` (runtime one-hot
                // vector) desugars to `gather(w, pos)` (`pos @ w`).
                if idxs.len() == 1 && base.ty.dims.len() == 2 {
                    if let Index::Expr(ie) = &idxs[0].v {
                        if self.const_int(ie, dims).is_err() {
                            if let Ok(idx_t) = self.expr(ie, env, dims, depth) {
                                if idx_t.ty.dims == vec![base.ty.dims[0]] {
                                    let out_ty = CTy {
                                        dt: DType::F16,
                                        dims: vec![base.ty.dims[1]],
                                    };
                                    return Ok(Typed {
                                        e: TExpr::Call(
                                            "gather".into(),
                                            vec![base, idx_t],
                                            Vec::new(),
                                        ),
                                        ty: out_ty,
                                    });
                                }
                            }
                        }
                    }
                }
                let mut tidx = Vec::new();
                let mut out_dims = Vec::new();
                for (i, ix) in idxs.iter().enumerate() {
                    let dim = base.ty.dims[i];
                    match &ix.v {
                        Index::Expr(ie) => {
                            match self.const_int(ie, dims) {
                                Ok(v) => {
                                    if v < 0 || v >= dim {
                                        return diag(
                                            format!("index {v} out of bounds for dim {dim}"),
                                            ix.line,
                                            ix.col,
                                        );
                                    }
                                    tidx.push(TIndex::Lit(v));
                                }
                                Err(_) if idxs.len() == 1 && base.ty.dims.len() == 1 => {
                                    // Runtime scalar index into a 1-D tensor.
                                    // Lowered as a gather/read operation in eval
                                    // and rejected only where a static graph
                                    // cannot represent it.
                                    let iv = self.expr(ie, env, dims, depth)?;
                                    if !iv.ty.is_scalar() {
                                        return diag(
                                            "runtime tensor index must be a scalar",
                                            ix.line,
                                            ix.col,
                                        );
                                    }
                                    let out_ty = CTy::scalar(base.ty.dt);
                                    return Ok(Typed {
                                        e: TExpr::Call(
                                            "__index".into(),
                                            vec![base.clone(), iv],
                                            Vec::new(),
                                        ),
                                        ty: out_ty,
                                    });
                                }
                                Err(_) => {
                                    return diag(
                                        "runtime tensor indexing currently requires a 1-D base and one scalar index",
                                        ix.line,
                                        ix.col,
                                    )
                                }
                            }
                        }
                        Index::Range(lo, hi) => {
                            let lv = match lo {
                                Some(e) => self.const_int(e, dims)?,
                                None => 0,
                            };
                            let hv = match hi {
                                Some(e) => self.const_int(e, dims)?,
                                None => dim,
                            };
                            if lv < 0 || hv > dim || lv >= hv {
                                return diag(
                                    format!("range {lv}..{hv} invalid for dim {dim}"),
                                    ix.line,
                                    ix.col,
                                );
                            }
                            tidx.push(TIndex::Range(lv, hv));
                            out_dims.push(hv - lv);
                        }
                    }
                }
                // remaining (unspecified) dims carry through
                out_dims.extend_from_slice(&base.ty.dims[idxs.len()..]);
                let ty = CTy {
                    dt: DType::F16,
                    dims: out_dims,
                };
                Ok(Typed {
                    e: TExpr::Index(Box::new(base), tidx),
                    ty,
                })
            }
            Expr::Field(base, f) => {
                // `kv.k` — a bare ident naming a state block. Checked
                // before `self.expr` because `kv` itself isn't a value.
                if let Expr::Ident(s) = &base.v {
                    if let Some(fields) = self.states.get(s) {
                        for (fname, fty) in fields {
                            if fname == &f.v {
                                self.used_states.insert((s.clone(), f.v.clone()));
                                return Ok(Typed {
                                    e: TExpr::Field(
                                        Box::new(Typed {
                                            e: TExpr::Ident(s.clone()),
                                            ty: CTy::scalar(DType::I32),
                                        }),
                                        f.v.clone(),
                                    ),
                                    ty: resolve_ty(dims, fty, l, c)?,
                                });
                            }
                        }
                        return diag(format!("state {s} has no field {}", f.v), l, c);
                    }
                }
                let _b = self.expr(base, env, dims, depth)?;
                diag("field access only on state blocks", l, c)
            }
        }
    }

    fn const_int(&mut self, e: &Sp<Expr>, dims: &Dims) -> CResult<i64> {
        match &e.v {
            Expr::Int(n) => Ok(*n),
            Expr::Ident(s) => match dims.get(s) {
                Some(Gen::Dim(v)) => Ok(*v),
                _ => diag(
                    format!("index {s} is not a compile-time dim"),
                    e.line,
                    e.col,
                ),
            },
            Expr::Unary(UnOp::Neg, a) => Ok(-self.const_int(a, dims)?),
            Expr::Bin(op, a, b)
                if matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
                ) =>
            {
                let x = self.const_int(a, dims)? as f64;
                let y = self.const_int(b, dims)? as f64;
                let v = match op {
                    BinOp::Add => x + y,
                    BinOp::Sub => x - y,
                    BinOp::Mul => x * y,
                    BinOp::Div if y != 0.0 => (x / y).floor(),
                    BinOp::Mod if y != 0.0 => x % y,
                    _ => return diag("invalid constant division", e.line, e.col),
                };
                Ok(v as i64)
            }
            _ => diag("index must be a constant or generic dim", e.line, e.col),
        }
    }

    fn matmul_ty(&self, a: &CTy, b: &CTy, l: usize, c: usize) -> CResult<CTy> {
        // v1: vector @ matrix and matrix @ matrix; b rank-2.
        if b.dims.len() != 2 {
            return diag(
                format!("matmul rhs must be rank-2, found {}", b.show()),
                l,
                c,
            );
        }
        let (k1, n) = (b.dims[0], b.dims[1]);
        match a.dims.len() {
            1 => {
                if a.dims[0] != k1 {
                    return diag(
                        format!(
                            "matmul: a[K={}] vs b[K={k1}, N={n}] — K mismatch",
                            a.dims[0]
                        ),
                        l,
                        c,
                    );
                }
                Ok(CTy {
                    dt: a.dt,
                    dims: vec![n],
                })
            }
            2 => {
                if a.dims[1] != k1 {
                    return diag(
                        format!(
                            "matmul: a[M={}, K={}] vs b[K={k1}, N={n}] — K mismatch",
                            a.dims[0], a.dims[1]
                        ),
                        l,
                        c,
                    );
                }
                Ok(CTy {
                    dt: a.dt,
                    dims: vec![a.dims[0], n],
                })
            }
            _ => diag(
                format!("matmul lhs must be rank-1 or 2, found {}", a.show()),
                l,
                c,
            ),
        }
    }

    fn elementwise_ty(&self, a: &CTy, b: &CTy, l: usize, c: usize) -> CResult<CTy> {
        if a.dims == b.dims {
            return Ok(a.clone());
        }
        if a.is_scalar() {
            return Ok(b.clone());
        }
        if b.is_scalar() {
            return Ok(a.clone());
        }
        diag(
            format!("shape mismatch: {} vs {}", a.show(), b.show()),
            l,
            c,
        )
    }

    fn call(
        &mut self,
        name: &str,
        pos: &[Sp<Expr>],
        named: &[(Sp<String>, Sp<Expr>)],
        env: &mut Env,
        dims: &mut Dims,
        depth: usize,
        l: usize,
        c: usize,
    ) -> CResult<Typed> {
        // `grad(loss_expr, param)` — reverse-mode AD.
        if name == "grad" {
            return self.grad_call(pos, env, dims, depth, l, c);
        }
        // user fn → inline
        if self.fns.contains_key(name) {
            let f = self.fns[name].clone();
            return self.inline(&f.v, pos, env, dims, depth, l, c);
        }
        let mut targs = Vec::new();
        for a in pos {
            targs.push(self.expr(a, env, dims, depth)?);
        }
        let mut tnamed = Vec::new();
        for (n, a) in named {
            tnamed.push((n.v.clone(), self.expr(a, env, dims, depth)?));
        }
        let ty = self.builtin_ret(name, &targs, &tnamed, l, c)?;
        Ok(Typed {
            e: TExpr::Call(name.to_string(), targs, tnamed),
            ty,
        })
    }

    /// recognize `s * grad(...)`, `grad(...)`, or a let-bound name for
    /// either — used to fold `w op= s*grad` into a ParamUpdate.
    fn grad_of<'x>(
        &self,
        mut e: &'x Sp<Expr>,
        letmap: &'x HashMap<String, Sp<Expr>>,
    ) -> Option<(f64, &'x Vec<Sp<Expr>>)> {
        let mut scale = 1.0;
        for _ in 0..4 {
            match &e.v {
                Expr::Call(n, pos, _) if n == "grad" => return Some((scale, pos)),
                Expr::Ident(s) => match letmap.get(s) {
                    Some(d) => e = d,
                    None => return None,
                },
                Expr::Bin(BinOp::Mul, a, b) => {
                    let sc = |e: &Sp<Expr>| match &e.v {
                        Expr::Lit(f) => Some(*f),
                        Expr::Int(n) => Some(*n as f64),
                        Expr::Unary(UnOp::Neg, i) => match &i.v {
                            Expr::Lit(f) => Some(-*f),
                            Expr::Int(n) => Some(-*n as f64),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(s) = sc(a) {
                        scale *= s;
                        e = b;
                    } else if let Some(s) = sc(b) {
                        scale *= s;
                        e = a;
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        None
    }

    /// `grad(loss(x, t, w), w)` — differentiate a scalar-producing call
    /// w.r.t. a named param. Result is a tensor shaped like the param.
    fn grad_call(
        &mut self,
        pos: &[Sp<Expr>],
        env: &mut Env,
        dims: &mut Dims,
        depth: usize,
        l: usize,
        c: usize,
    ) -> CResult<Typed> {
        if pos.len() != 2 {
            return diag("grad(loss_expr, param_name) expects 2 args", l, c);
        }
        let wrt = match &pos[1].v {
            Expr::Ident(s) => s.clone(),
            _ => {
                return diag(
                    "grad's second arg must be a param name",
                    pos[1].line,
                    pos[1].col,
                )
            }
        };
        let (_, pty, _) = self.params.get(&wrt).cloned().ok_or(()).map_err(|_| Diag {
            msg: format!("grad target {wrt:?} is not a param"),
            line: pos[1].line,
            col: pos[1].col,
        })?;
        let loss = self.expr(&pos[0], env, dims, depth)?;
        if !loss.ty.is_scalar() {
            return diag(
                format!("grad requires a scalar loss, found {}", loss.ty.show()),
                pos[0].line,
                pos[0].col,
            );
        }
        let pty = resolve_ty(dims, &pty, l, c)?;
        Ok(Typed {
            e: TExpr::Grad {
                loss: Box::new(loss),
                wrt,
            },
            ty: pty,
        })
    }

    fn builtin_ret(
        &self,
        name: &str,
        args: &[Typed],
        _named: &[(String, Typed)],
        l: usize,
        c: usize,
    ) -> CResult<CTy> {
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
            // v1/M2 lowerable set — the invariant is "everything that
            // typechecks lowers", so the admitted set IS the backend set.
            "shl" | "shr" => {
                arity(2)?;
                if !matches!(args[0].ty.dt, DType::I32 | DType::I64) {
                    return diag(
                        format!("{name} expects an integer tensor or scalar"),
                        l,
                        c,
                    );
                }
                if !args[1].ty.dims.is_empty() {
                    return diag(format!("{name} amount must be a scalar"), l, c);
                }
                Ok(args[0].ty.clone())
            }
            "relu" | "sigmoid" | "tanh" | "silu" | "softmax" | "gelu" => {
                arity(1)?;
                if args[0].ty.dims.is_empty() {
                    return diag(format!("{name} on scalar"), l, c);
                }
                Ok(args[0].ty.clone())
            }
            "concat" => {
                arity(2)?;
                if args[0].ty.dims.len() != 1 || args[1].ty.dims.len() != 1 {
                    return diag("concat(a[K1], b[K2]) expects two rank-1 vectors", l, c);
                }
                Ok(CTy {
                    dt: args[0].ty.dt,
                    dims: vec![args[0].ty.dims[0] + args[1].ty.dims[0]],
                })
            }
            "gather" | "embed" => {
                arity(2)?;
                if args[0].ty.dims.len() != 2 || args[1].ty.dims.len() != 1 {
                    return diag(
                        format!("{name}(table[V, D], onehot_idx[V]) expected"),
                        l,
                        c,
                    );
                }
                if args[0].ty.dims[0] != args[1].ty.dims[0] {
                    return diag(
                        format!(
                            "{name}: table has {} rows but index vector has length {}",
                            args[0].ty.dims[0], args[1].ty.dims[0]
                        ),
                        l,
                        c,
                    );
                }
                Ok(CTy {
                    dt: DType::F16,
                    dims: vec![args[0].ty.dims[1]],
                })
            }
            "rsoftmax" => {
                arity(1)?;
                if args[0].ty.dims.len() != 2 {
                    return diag("rsoftmax(x[R, C]) expects a rank-2 tensor", l, c);
                }
                Ok(args[0].ty.clone())
            }
            "rmsnorm" => {
                arity(2)?;
                if args[0].ty.dims.len() != 1 || args[1].ty.dims.len() != 1
                    || args[0].ty.dims[0] != args[1].ty.dims[0]
                {
                    return diag("rmsnorm(x[C], w[C]) expected", l, c);
                }
                Ok(args[0].ty.clone())
            }
            // pointer-head decision: `decide(hq[D], hos[K,D], wq[D,P],
            // wk[D,P]) -> [K]` — scores each option's hidden state
            // against the query hidden through the q/k projections,
            // softmaxes into a verdict distribution.
            "decide" => {
                arity(4)?;
                let (hq, hos, wq, wk) =
                    (&args[0].ty, &args[1].ty, &args[2].ty, &args[3].ty);
                if hq.dims.len() != 1
                    || hos.dims.len() != 2
                    || wq.dims.len() != 2
                    || wk.dims.len() != 2
                    || hos.dims[1] != hq.dims[0]
                    || wq.dims[0] != hq.dims[0]
                    || wk.dims[0] != hq.dims[0]
                    || wq.dims[1] != wk.dims[1]
                {
                    return diag(
                        "decide(hq[D], hos[K,D], wq[D,P], wk[D,P]) expected",
                        l,
                        c,
                    );
                }
                Ok(CTy {
                    dt: args[0].ty.dt,
                    dims: vec![hos.dims[0]],
                })
            }
            // scalar loss — only meaningful as a `grad` target; the scalar
            // itself never materializes on-chip.
            "mse" => {
                arity(2)?;
                if args[0].ty.dims != args[1].ty.dims {
                    return diag("mse args must match shapes", l, c);
                }
                Ok(CTy::scalar(DType::F32))
            }
            // `outer(a[T], b[D]) -> [T, D]` — packed row×col product, the
            // cache-write primitive (and the weight-grad shape).
            "outer" => {
                arity(2)?;
                if args[0].ty.dims.len() != 1 || args[1].ty.dims.len() != 1 {
                    return diag("outer expects two vectors", l, c);
                }
                Ok(CTy {
                    dt: args[0].ty.dt,
                    dims: vec![args[0].ty.dims[0], args[1].ty.dims[0]],
                })
            }
            "__ret" => {
                arity(1)?;
                Ok(args[0].ty.clone())
            }
            _ => diag(
                format!("unknown function {name:?} — builtins: relu sigmoid tanh silu gelu softmax rmsnorm concat gather embed mse outer decide"),
                l,
                c,
            ),
        }
    }

    fn inline(
        &mut self,
        f: &Fn,
        pos: &[Sp<Expr>],
        env: &mut Env,
        dims: &mut Dims,
        depth: usize,
        l: usize,
        c: usize,
    ) -> CResult<Typed> {
        if pos.len() != f.args.len() {
            return diag(
                format!(
                    "{} expects {} args, found {}",
                    f.name,
                    f.args.len(),
                    pos.len()
                ),
                l,
                c,
            );
        }
        // bind callee dims from concrete arg types
        let mut cdims: Dims = dims.clone();
        let mut cenv: Env = HashMap::new();
        let mut targs = Vec::new();
        for ((an, aty), ae) in f.args.iter().zip(pos.iter()) {
            let ta = self.expr(ae, env, dims, depth)?;
            unify(&mut cdims, &aty.v, &ta.ty, ae.line, ae.col)?;
            cenv.insert(an.v.clone(), ta.ty.clone());
            targs.push(ta);
        }
        // declared generic dims must all get bound by arg unification
        for d in &f.dims {
            if !cdims.contains_key(&d.v) {
                return diag(
                    format!("dim {} of {} is not bound by arguments", d.v, f.name),
                    d.line,
                    d.col,
                );
            }
        }
        let mut letmap = HashMap::new();
        let (body, last) = self.body(&f.body, &mut cenv, &mut cdims, depth + 1, &mut letmap)?;
        let ret = match last {
            Some(t) => t,
            None => return diag(format!("{} has no result expression", f.name), l, c),
        };
        if let Some(rt) = &f.ret {
            let want = resolve_ty(&cdims, &rt.v, rt.line, rt.col)?;
            if want.dims != ret.ty.dims {
                return diag(
                    format!(
                        "{} declared -> {} but returns {}",
                        f.name,
                        want.show(),
                        ret.ty.show()
                    ),
                    rt.line,
                    rt.col,
                );
            }
        }
        // move actual args into the block so evaluation order is respected
        let mut stmts = Vec::new();
        for (i, ta) in targs.into_iter().enumerate() {
            let nm = format!("__arg{i}");
            cenv.insert(nm.clone(), ta.ty.clone());
            stmts.push(TStmt::Let { name: nm, expr: ta });
        }
        // rebind arg names to __argN names inside the block? — instead: emit
        // aliases mapping arg names to the evaluated values.
        let mut aliased = Vec::new();
        for (i, (an, _)) in f.args.iter().enumerate() {
            aliased.push(TStmt::Let {
                name: an.v.clone(),
                expr: Typed {
                    e: TExpr::Ident(format!("__arg{i}")),
                    ty: cenv[&format!("__arg{i}")].clone(),
                },
            });
        }
        stmts.extend(aliased);
        stmts.extend(body);
        Ok(Typed {
            e: TExpr::Block(stmts, Box::new(ret.clone())),
            ty: ret.ty,
        })
    }

    /// resolve `uncall f(...)` to the compiler-derived or hand-written
    /// inverse declaration of a tensor `rev fn`.
    fn resolve_inverse_name(&self, name: &str, l: usize, c: usize) -> CResult<String> {
        let f = self.fns.get(name).ok_or(()).map_err(|_| Diag {
            msg: format!("`uncall {name}` — unknown function"),
            line: l,
            col: c,
        })?;
        if f.v.target != Target::Rev {
            return diag(
                format!("`uncall {name}` requires a `rev fn` — only reversible functions have inverses"),
                l,
                c,
            );
        }
        let inv = f
            .v
            .inv
            .as_ref()
            .map(|i| i.v.clone())
            .unwrap_or_else(|| format!("{name}_inv"));
        if !self.fns.contains_key(&inv) {
            return diag(
                format!("`uncall {name}` — inverse `{inv}` was not derived (unsupported rev signature)"),
                l,
                c,
            );
        }
        Ok(inv)
    }

    /// typecheck a statement list; returns (stmts, trailing-expr).
    /// `letmap` records let-bound source exprs so param updates like
    /// `w -= lr * dw` can fold through the binding to a grad call.
    fn body(
        &mut self,
        stmts: &[Sp<Stmt>],
        env: &mut Env,
        dims: &mut Dims,
        depth: usize,
        letmap: &mut HashMap<String, Sp<Expr>>,
    ) -> CResult<(Vec<TStmt>, Option<Typed>)> {
        let mut out = Vec::new();
        let mut last = None;
        for (i, s) in stmts.iter().enumerate() {
            let terminal = i + 1 == stmts.len();
            match &s.v {
                Stmt::Let {
                    name,
                    hty,
                    ty,
                    expr,
                    ..
                } => {
                    if hty.is_some() {
                        return diag("host type annotation inside an ane fn", name.line, name.col);
                    }
                    letmap.insert(name.v.clone(), expr.clone());
                    let te = self.expr(expr, env, dims, depth)?;
                    if let Some(dt) = ty {
                        let want = resolve_ty(dims, &dt.v, dt.line, dt.col)?;
                        if want.dims != te.ty.dims {
                            return diag(
                                format!(
                                    "{}: declared {} but expression is {}",
                                    name.v,
                                    want.show(),
                                    te.ty.show()
                                ),
                                dt.line,
                                dt.col,
                            );
                        }
                    }
                    env.insert(name.v.clone(), te.ty.clone());
                    out.push(TStmt::Let {
                        name: name.v.clone(),
                        expr: te,
                    });
                    if terminal {
                        last = None;
                    }
                }
                Stmt::Assign { name, op, expr } => {
                    // `frozen`/`sealed` params are immutable identity —
                    // only `trainable` params may be reassigned.
                    if let Some((q, _, _)) = self.params.get(&name.v) {
                        if *q != Qual::Trainable {
                            return diag(
                                format!("cannot assign to {:?} param {:?}", q, name.v),
                                name.line,
                                name.col,
                            );
                        }
                        // `w op= s * grad(loss, w)` → folded ParamUpdate.
                        if let Some((scale, pos)) = self.grad_of(expr, letmap) {
                            let sign = match op {
                                AssignOp::Add => 1.0,
                                AssignOp::Sub => -1.0,
                                _ => {
                                    return diag(
                                        "param updates support += and -= in v1",
                                        s.line,
                                        s.col,
                                    )
                                }
                            };
                            let grad =
                                self.grad_call(pos, env, dims, depth, expr.line, expr.col)?;
                            out.push(TStmt::ParamUpdate {
                                param: name.v.clone(),
                                scale: sign * scale,
                                grad,
                            });
                            continue;
                        }
                    }
                    let cur = env.get(&name.v).cloned().ok_or(()).map_err(|_| Diag {
                        msg: format!("assignment to undeclared {}", name.v),
                        line: name.line,
                        col: name.col,
                    })?;
                    let te = self.expr(expr, env, dims, depth)?;
                    if te.ty.dims != cur.dims {
                        return diag(
                            format!(
                                "assign: {} is {}, expr is {}",
                                name.v,
                                cur.show(),
                                te.ty.show()
                            ),
                            s.line,
                            s.col,
                        );
                    }
                    out.push(TStmt::Assign {
                        name: name.v.clone(),
                        op: *op,
                        expr: te,
                    });
                }
                Stmt::Store { target, op, expr } => {
                    let ts = self.store(target, op, expr, env, dims, depth, s.line, s.col)?;
                    out.push(ts);
                }
                Stmt::Return(re) => {
                    // `return e` marks the result, same as the old __ret
                    // desugar — mid-body it evaluates and discards.
                    let e = match re {
                        Some(e) => e.clone(),
                        None => return diag("bare return — ane fns end in a value", s.line, s.col),
                    };
                    let marker = sp(Expr::Call("__ret".into(), vec![e], vec![]), s.line, s.col);
                    let te = self.expr(&marker, env, dims, depth)?;
                    if terminal {
                        last = Some(te);
                    } else {
                        out.push(TStmt::Expr(te));
                    }
                }
                Stmt::If { cond, then, els } => {
                    if let Ok(take_then) = const_bool(cond, dims) {
                        let branch = if take_then { then } else { els };
                        let saved_env = env.clone();
                        let saved_lm = letmap.clone();
                        let (stmts, branch_last) =
                            self.body(branch, env, dims, depth, letmap)?;
                        if let Some(t) = branch_last {
                            if terminal {
                                last = Some(t);
                            } else {
                                out.push(TStmt::Expr(t));
                            }
                        }
                        out.extend(stmts);
                        *env = saved_env;
                        *letmap = saved_lm;
                    } else {
                        // Runtime condition: type both branches and emit a
                        // real select node. Scalar conditions choose one
                        // branch; tensor conditions select lane-wise.
                        let cond_t = self.expr(cond, env, dims, depth)?;
                        let mut then_env = env.clone();
                        let mut then_lm = letmap.clone();
                        let (then_stmts, then_last) = self.body(
                            then,
                            &mut then_env,
                            dims,
                            depth,
                            &mut then_lm,
                        )?;
                        let mut else_env = env.clone();
                        let mut else_lm = letmap.clone();
                        let (else_stmts, else_last) = self.body(
                            els,
                            &mut else_env,
                            dims,
                            depth,
                            &mut else_lm,
                        )?;
                        if then_last.is_some() != else_last.is_some() {
                            return diag(
                                "runtime `if`: both branches must produce a value or neither may",
                                s.line,
                                s.col,
                            );
                        }
                        let wrap = |stmts: Vec<TStmt>, v: Typed| -> Typed {
                            if stmts.is_empty() {
                                v
                            } else {
                                let ty = v.ty.clone();
                                Typed {
                                    e: TExpr::Block(stmts, Box::new(v)),
                                    ty,
                                }
                            }
                        };
                        let (mut tv, mut ev) = match (then_last, else_last) {
                            (Some(a), Some(b)) => (wrap(then_stmts, a), wrap(else_stmts, b)),
                            (None, None) => {
                                let unit = CTy::scalar(DType::I32);
                                let z = Typed {
                                    e: TExpr::Int(0),
                                    ty: unit,
                                };
                                (wrap(then_stmts, z.clone()), wrap(else_stmts, z))
                            }
                            _ => unreachable!(),
                        };
                        let res_ty = self.elementwise_ty(&tv.ty, &ev.ty, s.line, s.col)?;
                        if !cond_t.ty.is_scalar() && cond_t.ty.dims != res_ty.dims {
                            return diag(
                                format!(
                                    "runtime `if` condition shape {} does not match branch shape {}",
                                    cond_t.ty.show(),
                                    res_ty.show()
                                ),
                                s.line,
                                s.col,
                            );
                        }
                        // Normalize scalar/tensor branch shapes so the select
                        // node always sees matching result types.
                        if tv.ty != res_ty {
                            tv = Typed {
                                e: TExpr::Call(
                                    "__broadcast".into(),
                                    vec![tv],
                                    Vec::new(),
                                ),
                                ty: res_ty.clone(),
                            };
                        }
                        if ev.ty != res_ty {
                            ev = Typed {
                                e: TExpr::Call(
                                    "__broadcast".into(),
                                    vec![ev],
                                    Vec::new(),
                                ),
                                ty: res_ty.clone(),
                            };
                        }
                        let sel = Typed {
                            e: TExpr::Call(
                                "__select".into(),
                                vec![cond_t, tv, ev],
                                Vec::new(),
                            ),
                            ty: res_ty,
                        };
                        if terminal {
                            last = Some(sel);
                        } else {
                            out.push(TStmt::Expr(sel));
                        }
                    }
                }
                Stmt::RevIf {
                    test,
                    assertion,
                    then,
                    els,
                } => {
                    let test_v = const_bool(test, dims)?;
                    let assert_v = const_bool(assertion, dims)?;
                    if test_v != assert_v {
                        return diag(
                            "tensor `fi` assertion does not match the taken branch at compile time",
                            s.line,
                            s.col,
                        );
                    }
                    let branch = if test_v { then } else { els };
                    let saved_env = env.clone();
                    let saved_lm = letmap.clone();
                    let (stmts, branch_last) =
                        self.body(branch, env, dims, depth, letmap)?;
                    if let Some(t) = branch_last {
                        if terminal {
                            last = Some(t);
                        } else {
                            out.push(TStmt::Expr(t));
                        }
                    }
                    out.extend(stmts);
                    *env = saved_env;
                    *letmap = saved_lm;
                }
                Stmt::For {
                    var,
                    lo,
                    hi,
                    body,
                } => {
                    let const_bounds = (
                        const_num_let(lo, dims, letmap),
                        const_num_let(hi, dims, letmap),
                    );
                    match const_bounds {
                        (Ok(lo_v), Ok(hi_v)) => {
                            if lo_v.fract() != 0.0 || hi_v.fract() != 0.0 {
                                return diag(
                                    "tensor `for` bounds must be integers",
                                    lo.line,
                                    lo.col,
                                );
                            }
                            let lo_i = lo_v as i64;
                            let hi_i = hi_v as i64;
                            if hi_i < lo_i {
                                return diag("tensor `for` range is empty/inverted", s.line, s.col);
                            }
                            let trips = hi_i - lo_i;
                            if trips > MAX_TENSOR_LOOP_TRIPS {
                                return diag(
                                    format!(
                                        "tensor `for` trip count {trips} exceeds unroll cap {MAX_TENSOR_LOOP_TRIPS}"
                                    ),
                                    s.line,
                                    s.col,
                                );
                            }
                            let saved_env = env.clone();
                            let saved_lm = letmap.clone();
                            for i in lo_i..hi_i {
                                let repl = sp(Expr::Int(i), var.line, var.col);
                                let iter_body: Vec<Sp<Stmt>> = body
                                    .iter()
                                    .map(|st| subst_stmt(st, &var.v, &repl))
                                    .collect();
                                let (stmts, iter_last) =
                                    self.body(&iter_body, env, dims, depth, letmap)?;
                                if let Some(t) = iter_last {
                                    if i + 1 == hi_i && terminal {
                                        last = Some(t);
                                    } else {
                                        out.push(TStmt::Expr(t));
                                    }
                                }
                                out.extend(stmts);
                            }
                            *env = saved_env;
                            *letmap = saved_lm;
                        }
                        _ => {
                            // Runtime loop: bounds are scalar values computed
                            // at execution time. The body is typed once with
                            // the loop variable bound as an integer scalar;
                            // the evaluator runs it for each iteration.
                            let lo_t = self.expr(lo, env, dims, depth)?;
                            let hi_t = self.expr(hi, env, dims, depth)?;
                            if !lo_t.ty.is_scalar() || !hi_t.ty.is_scalar() {
                                return diag(
                                    "runtime tensor `for` bounds must be scalar expressions",
                                    s.line,
                                    s.col,
                                );
                            }
                            let mut benv = env.clone();
                            benv.insert(var.v.clone(), CTy::scalar(DType::I32));
                            let mut blm = letmap.clone();
                            let (bstmts, blast) =
                                self.body(body, &mut benv, dims, depth, &mut blm)?;
                            let body_ty = blast
                                .as_ref()
                                .map(|t| t.ty.clone())
                                .unwrap_or_else(|| CTy::scalar(DType::I32));
                            let tail = blast.unwrap_or(Typed {
                                e: TExpr::Int(0),
                                ty: body_ty.clone(),
                            });
                            let body_expr = Typed {
                                e: TExpr::Block(bstmts, Box::new(tail)),
                                ty: body_ty.clone(),
                            };
                            let var_mark = Typed {
                                e: TExpr::Ident(var.v.clone()),
                                ty: CTy::scalar(DType::I32),
                            };
                            let call_ty = body_ty;
                            let for_expr = Typed {
                                e: TExpr::Call(
                                    "__for".into(),
                                    vec![lo_t, hi_t, body_expr, var_mark],
                                    Vec::new(),
                                ),
                                ty: call_ty,
                            };
                            if terminal {
                                last = Some(for_expr);
                            } else {
                                out.push(TStmt::Expr(for_expr));
                            }
                        }
                    }
                }
                Stmt::Match { .. } | Stmt::While { .. } | Stmt::Break | Stmt::Continue => {
                    return diag(
                        "only constant `for` and compile-time `if` are supported in a tensor fn; match/while/break/continue are host-stratum",
                        s.line,
                        s.col,
                    )
                }
                Stmt::Expr(e) => {
                    if let Expr::Call(n, pos, named) = &e.v {
                        if n == "adam" {
                            if pos.len() < 2 || pos.len() > 3 {
                                return diag(
                                    "adam(param, grad(loss, param) [, lr]) expects 2-3 args",
                                    e.line,
                                    e.col,
                                );
                            }
                            let pname = match &pos[0].v {
                                Expr::Ident(s) => s.clone(),
                                _ => {
                                    return diag(
                                        "adam's first arg must be a trainable param",
                                        pos[0].line,
                                        pos[0].col,
                                    )
                                }
                            };
                            match self.params.get(&pname) {
                                Some((Qual::Trainable, _, _)) => {}
                                Some((q, _, _)) => {
                                    return diag(
                                        format!(
                                            "adam target {pname:?} is {q:?}, must be trainable"
                                        ),
                                        pos[0].line,
                                        pos[0].col,
                                    )
                                }
                                None => {
                                    return diag(
                                        format!("adam target {pname:?} is not a param"),
                                        pos[0].line,
                                        pos[0].col,
                                    )
                                }
                            }
                            let (_, gpos) =
                                self.grad_of(&pos[1], letmap).ok_or(()).map_err(|_| Diag {
                                    msg: "adam's second arg must be `grad(loss, param)`".into(),
                                    line: pos[1].line,
                                    col: pos[1].col,
                                })?;
                            let grad =
                                self.grad_call(gpos, env, dims, depth, pos[1].line, pos[1].col)?;
                            let lr = pos
                                .get(2)
                                .or_else(|| named.iter().find(|(k, _)| k.v == "lr").map(|(_, v)| v))
                                .and_then(|le| match le.v {
                                    Expr::Lit(f) => Some(f),
                                    Expr::Int(i) => Some(i as f64),
                                    _ => None,
                                })
                                .unwrap_or(0.01);
                            out.push(TStmt::AdamUpdate {
                                param: pname,
                                lr,
                                grad,
                            });
                            continue;
                        }
                    }
                    let te = self.expr(e, env, dims, depth)?;
                    if terminal {
                        // the trailing expression is the block's result —
                        // it is evaluated once as `last`, not again as a stmt.
                        last = Some(te);
                    } else {
                        out.push(TStmt::Expr(te));
                    }
                }
                Stmt::Swap { left, right } => {
                    let lname = match &left.v {
                        Expr::Ident(n) => n.clone(),
                        _ => {
                            return diag(
                                "`<=>` operands must be plain variable names",
                                left.line,
                                left.col,
                            )
                        }
                    };
                    let rname = match &right.v {
                        Expr::Ident(n) => n.clone(),
                        _ => {
                            return diag(
                                "`<=>` operands must be plain variable names",
                                right.line,
                                right.col,
                            )
                        }
                    };
                    if env.get(&lname).is_none() || env.get(&rname).is_none() {
                        return diag(
                            "`<=>` operands must both be bound tensor names",
                            s.line,
                            s.col,
                        );
                    }
                    out.push(TStmt::Swap {
                        left: lname,
                        right: rname,
                    });
                }
                Stmt::Uncall { name, args } => {
                    let inv = self.resolve_inverse_name(&name.v, s.line, s.col)?;
                    let call = sp(
                        Expr::Call(inv, args.clone(), Vec::new()),
                        s.line,
                        s.col,
                    );
                    let te = self.expr(&call, env, dims, depth)?;
                    if terminal {
                        last = Some(te);
                    } else {
                        out.push(TStmt::Expr(te));
                    }
                }
            }
        }
        Ok((out, last))
    }

    /// `kv.k = e` | `kv.k += e` | `kv.k[pos] = e` — state-field writes.
    /// Index writes desugar to `field + outer(pos, val)` — additive by
    /// construction because packed tensors only route `add` on-chip.
    /// The `pos` index is a one-hot vector, not a scalar — scatter by
    /// mask is the hardware's native scatter.
    fn store(
        &mut self,
        target: &Sp<Expr>,
        op: &AssignOp,
        expr: &Sp<Expr>,
        env: &mut Env,
        dims: &mut Dims,
        depth: usize,
        l: usize,
        c: usize,
    ) -> CResult<TStmt> {
        // target → (state, field, index-exprs?)
        let (sname, fname, idxs) = match &target.v {
            Expr::Field(b, f) => match &b.v {
                Expr::Ident(s) => (s.clone(), f.v.clone(), None),
                _ => {
                    return diag(
                        "store target must be a state field",
                        target.line,
                        target.col,
                    )
                }
            },
            Expr::Index(b, idxs) => match &b.v {
                Expr::Field(fb, f) => match &fb.v {
                    Expr::Ident(s) => (s.clone(), f.v.clone(), Some(idxs)),
                    _ => {
                        return diag(
                            "store target must be a state field",
                            target.line,
                            target.col,
                        )
                    }
                },
                _ => {
                    return diag(
                        "scatter writes target state fields — `kv.k[pos] = e`",
                        target.line,
                        target.col,
                    )
                }
            },
            _ => {
                return diag(
                    "store target must be `state.field` or `state.field[i]`",
                    target.line,
                    target.col,
                )
            }
        };
        let fields = self
            .states
            .get(&sname)
            .cloned()
            .ok_or(())
            .map_err(|_| Diag {
                msg: format!("{sname:?} is not a state block"),
                line: target.line,
                col: target.col,
            })?;
        let fty = fields
            .iter()
            .find(|(n, _)| n == &fname)
            .map(|(_, t)| t.clone())
            .ok_or(())
            .map_err(|_| Diag {
                msg: format!("state {sname} has no field {fname}"),
                line: target.line,
                col: target.col,
            })?;
        let fct = resolve_ty(dims, &fty, l, c)?;
        self.used_states.insert((sname.clone(), fname.clone()));
        let key = format!("{sname}.{fname}");
        let port = format!("{sname}_{fname}");
        // `s.f` as a source expr (for += / scatter desugars)
        let fref = |line: usize, col: usize| -> Sp<Expr> {
            sp(
                Expr::Field(
                    Box::new(sp(Expr::Ident(sname.clone()), line, col)),
                    sp(fname.clone(), line, col),
                ),
                line,
                col,
            )
        };
        let desugared: Sp<Expr> = match (idxs, op) {
            // `s.f = e` — the name just rebinds to the new value
            (None, AssignOp::Set) => expr.clone(),
            // `s.f += e` → `s.f + e` — the packed add route
            (None, AssignOp::Add) => sp(
                Expr::Bin(BinOp::Add, Box::new(fref(l, c)), Box::new(expr.clone())),
                l,
                c,
            ),
            (None, _) => {
                return diag(
                    "state fields support `=` and `+=` — the packed route is add-only",
                    target.line,
                    target.col,
                )
            }
            // `s.f[p] = e` / `s.f[p] += e` → `s.f + outer(p, e)` —
            // additive write; fresh cache slots start zeroed.
            (Some(ix), AssignOp::Set) | (Some(ix), AssignOp::Add) => {
                if ix.len() != 1 {
                    return diag(
                        "v1 scatter writes one index — `s.f[p] = e`",
                        target.line,
                        target.col,
                    );
                }
                let pos = match &ix[0].v {
                    Index::Expr(e) => e.clone(),
                    Index::Range(..) => {
                        return diag(
                            "scatter index is a one-hot vector, not a range",
                            ix[0].line,
                            ix[0].col,
                        )
                    }
                };
                // the index must be a runtime vector matching dim 0
                let pos_t = self.expr(&pos, env, dims, depth)?;
                if pos_t.ty.dims.len() != 1 || pos_t.ty.dims[0] != fct.dims[0] {
                    return diag(
                        format!(
                            "scatter index {} must be a one-hot vector [{}]",
                            pos_t.ty.show(),
                            fct.dims[0]
                        ),
                        ix[0].line,
                        ix[0].col,
                    );
                }
                let val_t = self.expr(expr, env, dims, depth)?;
                let want = &fct.dims[1..];
                if val_t.ty.dims != want {
                    return diag(
                        format!(
                            "scatter value {} must be [{}]",
                            val_t.ty.show(),
                            want.iter()
                                .map(|d| d.to_string())
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                        expr.line,
                        expr.col,
                    );
                }
                let outer = sp(
                    Expr::Call("outer".into(), vec![pos, expr.clone()], vec![]),
                    l,
                    c,
                );
                sp(
                    Expr::Bin(BinOp::Add, Box::new(fref(l, c)), Box::new(outer)),
                    l,
                    c,
                )
            }
            (Some(ix), AssignOp::Sub) => {
                if ix.len() != 1 {
                    return diag(
                        "v1 scatter writes one index — `s.f[p] -= e`",
                        target.line,
                        target.col,
                    );
                }
                let pos = match &ix[0].v {
                    Index::Expr(e) => e.clone(),
                    Index::Range(..) => {
                        return diag(
                            "scatter index is a one-hot vector, not a range",
                            ix[0].line,
                            ix[0].col,
                        )
                    }
                };
                let outer = sp(
                    Expr::Call(
                        "outer".into(),
                        vec![
                            pos,
                            sp(
                                Expr::Unary(UnOp::Neg, Box::new(expr.clone())),
                                expr.line,
                                expr.col,
                            ),
                        ],
                        vec![],
                    ),
                    l,
                    c,
                );
                sp(
                    Expr::Bin(BinOp::Add, Box::new(fref(l, c)), Box::new(outer)),
                    l,
                    c,
                )
            }
            (Some(_), _) => {
                return diag(
                    "state scatter supports `=`, `+=`, `-=`",
                    target.line,
                    target.col,
                )
            }
        };
        let te = self.expr(&desugared, env, dims, depth)?;
        if te.ty.dims != fct.dims {
            return diag(
                format!(
                    "state update {} produces {} — field is {}",
                    key,
                    te.ty.show(),
                    fct.show()
                ),
                l,
                c,
            );
        }
        Ok(TStmt::StateUpdate {
            key,
            port,
            expr: te,
        })
    }
}

/// A fully-checked file: one TProgram per compilable ane fn plus,
/// in organism mode, the typed host stratum.
pub struct Checked {
    /// (name, program) — deterministic order.
    pub ane: Vec<(String, TProgram)>,
    /// the host stratum, present iff the file has `host fn`s.
    pub host: Option<crate::hostck::HProgram>,
    /// lowered gate-level DAG for quantum host functions, when present.
    pub quantum: Option<crate::quantum::QuantumDag>,
    /// true when a `host fn main` exists — the organism entry.
    pub organism: bool,
    pub invariants: Vec<String>,
    pub caps: Vec<String>,
}

pub(crate) fn collect(
    p: &Program,
) -> CResult<(
    Ck,
    Vec<String>,
    Vec<String>,
    Vec<(String, String)>,
    Vec<Sp<HFn>>,
    Vec<Sp<ExternFn>>,
    Vec<(String, Vec<(String, HTy)>)>,
    Vec<(String, Vec<(String, Vec<HTy>)>)>,
    Vec<(String, Ty, Option<String>)>,
)> {
    let mut ck = Ck {
        fns: HashMap::new(),
        params: HashMap::new(),
        states: HashMap::new(),
        ios: Vec::new(),
        used_states: std::collections::HashSet::new(),
    };
    let mut invariants = Vec::new();
    let mut caps = Vec::new();
    let mut provenance = Vec::new();
    let mut hostfns = Vec::new();
    let mut externs = Vec::new();
    let mut structs = Vec::new();
    let mut enums = Vec::new();
    let mut tables = Vec::new();
    // provenance keys must be known before params cite them — a
    // `lineage k` clause may only reference a declared key.
    let prov_keys: std::collections::HashSet<String> = p
        .decls
        .iter()
        .filter_map(|d| {
            if let Decl::Provenance(kvs) = d {
                Some(kvs.iter().map(|(k, _)| k.v.clone()))
            } else {
                None
            }
        })
        .flatten()
        .collect();
    for d in &p.decls {
        match d {
            Decl::Import { .. } => {}
            Decl::Invariant(n) => invariants.push(n.v.clone()),
            Decl::Cap(cs) => caps.extend(cs.iter().map(|c| c.v.clone())),
            Decl::Provenance(kvs) => {
                provenance.extend(kvs.iter().map(|(k, v)| (k.v.clone(), v.v.clone())))
            }
            Decl::Param {
                name,
                qual,
                ty,
                src,
                lineage,
            } => {
                if let Some(k) = lineage {
                    if !prov_keys.contains(&k.v) {
                        return diag(
                            format!(
                                "param `{}` claims lineage `{}` — not declared in `provenance {{ }}`",
                                name.v, k.v
                            ),
                            k.line,
                            k.col,
                        );
                    }
                }
                ck.params.insert(
                    name.v.clone(),
                    (*qual, ty.v.clone(), src.as_ref().map(|s| s.v.clone())),
                );
            }
            Decl::Io { name, dir, ty } => {
                let dims = Dims::new();
                let ct = resolve_ty(&dims, &ty.v, ty.line, ty.col)?;
                ck.ios.push((name.v.clone(), *dir, ct));
            }
            Decl::State { name, fields } => {
                ck.states.insert(
                    name.v.clone(),
                    fields
                        .iter()
                        .map(|(f, t)| (f.v.clone(), t.v.clone()))
                        .collect(),
                );
            }
            Decl::Struct { name, fields } => {
                structs.push((
                    name.v.clone(),
                    fields
                        .iter()
                        .map(|(f, t)| (f.v.clone(), t.v.clone()))
                        .collect(),
                ));
            }
            Decl::Enum { name, variants } => {
                enums.push((
                    name.v.clone(),
                    variants
                        .iter()
                        .map(|(vn, ptys)| {
                            (vn.v.clone(), ptys.iter().map(|t| t.v.clone()).collect())
                        })
                        .collect(),
                ));
            }
            Decl::ExternFn(ef) => {
                externs.push(ef.clone());
            }
            Decl::Fn(f) => {
                ck.fns.insert(f.v.name.clone(), f.clone());
            }
            Decl::HostFn(f) => {
                hostfns.push(f.clone());
            }
            Decl::Treaty { .. } => {}
            Decl::Table { name, ty, src } => {
                tables.push((
                    name.v.clone(),
                    ty.v.clone(),
                    src.as_ref().map(|s| s.v.clone()),
                ));
            }
            _ => {}
        }
    }
    Ok((
        ck, invariants, caps, provenance, hostfns, externs, structs, enums, tables,
    ))
}

impl Ck {
    /// check one concrete-signature ane fn as a standalone program:
    /// its args are the io ins, its result the io out named `out`.
    /// Generic fns stay inline-only — a program needs literal shapes.
    fn program_for(
        &mut self,
        f: &Sp<Fn>,
        invariants: Vec<String>,
        caps: Vec<String>,
        provenance: Vec<(String, String)>,
    ) -> CResult<TProgram> {
        if !f.v.dims.is_empty() {
            return diag(
                format!(
                    "{} has generic dims — programs need concrete signatures",
                    f.v.name
                ),
                f.line,
                f.col,
            );
        }
        self.used_states.clear();
        let mut dims = Dims::new();
        let mut env = Env::new();
        let mut ios = Vec::new();
        let mut arg_ports = Vec::new();
        for (an, aty) in &f.v.args {
            let ct = resolve_ty(&dims, &aty.v, aty.line, aty.col)?;
            env.insert(an.v.clone(), ct.clone());
            ios.push((an.v.clone(), IoDir::In, ct));
            arg_ports.push((an.v.clone(), an.v.clone()));
        }
        let mut tparams = Vec::new();
        let mut pdims = Dims::new();
        let mut sorted: Vec<_> = self.params.iter().collect();
        sorted.sort_by(|a, b| a.0.cmp(b.0));
        for (n, (q, t, s)) in sorted {
            let ct = resolve_ty(&mut pdims, t, 0, 0)?;
            tparams.push(TParam {
                name: n.clone(),
                qual: *q,
                ty: ct,
                src: s.clone(),
            });
        }
        for (n, (_, t, _)) in self.params.clone() {
            if let Ok(ct) = resolve_ty(&dims, &t, 0, 0) {
                env.insert(n, ct);
            }
        }
        let mut letmap = HashMap::new();
        let (body, last) = self.body(&f.v.body, &mut env, &mut dims, 0, &mut letmap)?;
        let ret = last.ok_or(()).map_err(|_| Diag {
            msg: format!(
                "{} must end in a result expression — a program needs an output",
                f.v.name
            ),
            line: f.line,
            col: f.col,
        })?;
        if let Some(rt) = &f.v.ret {
            let want = resolve_ty(&dims, &rt.v, rt.line, rt.col)?;
            if want.dims != ret.ty.dims {
                return diag(
                    format!(
                        "{} declared -> {} but returns {}",
                        f.v.name,
                        want.show(),
                        ret.ty.show()
                    ),
                    rt.line,
                    rt.col,
                );
            }
        }
        ios.push(("out".to_string(), IoDir::Out, ret.ty.clone()));
        // only the fields this program actually touches — a shared
        // `state` decl instances per program, not globally.
        let mut states = Vec::new();
        let mut snames: Vec<_> = self.states.iter().collect();
        snames.sort_by(|a, b| a.0.cmp(b.0));
        for (sname, fields) in snames {
            for (fname, fty) in fields {
                if !self.used_states.contains(&(sname.clone(), fname.clone())) {
                    continue;
                }
                let ct = resolve_ty(&Dims::new(), fty, 0, 0)?;
                states.push((format!("{sname}.{fname}"), format!("{sname}_{fname}"), ct));
            }
        }
        Ok(TProgram {
            ios,
            params: tparams,
            invariants,
            caps,
            provenance,
            arg_ports,
            body,
            ret,
            states,
            target: f.v.target,
            site: f.v.site,
        })
    }
}

/// organism-aware entry point: every concrete ane fn becomes a
/// program; host fns check against their signatures.
pub fn check_all(p: &Program) -> CResult<Checked> {
    // reversibility is checked on the AST before any lowering — a
    // `rev fn` that fails revck never reaches typeck.
    crate::revck::check(p)?;
    // synthesize compiler-derived inverses for `rev fn`s without an
    // `inv` clause — they compile as ordinary tensor programs, so
    // `uncall`/direct calls resolve through the normal program table.
    let inv_decls = crate::rev_lower::inverses(p);
    let p2;
    let p = if inv_decls.is_empty() {
        p
    } else {
        p2 = Program {
            decls: p.decls.iter().cloned().chain(inv_decls).collect(),
        };
        &p2
    };
    let (mut ck, invariants, caps, provenance, hostfns, externs, structs, enums, tables) =
        collect(p)?;
    if hostfns.is_empty() {
        let prog = check(p)?;
        return Ok(Checked {
            ane: vec![("main".to_string(), prog)],
            host: None,
            quantum: None,
            organism: false,
            invariants,
            caps,
        });
    }
    if !ck.ios.is_empty() {
        let d = p
            .decls
            .iter()
            .find_map(|d| match d {
                Decl::Io { name, .. } => Some(name.clone()),
                _ => None,
            })
            .unwrap();
        return diag(
            "io decls belong to the single-program form — in an organism file an ane fn's signature IS its io",
            d.line,
            d.col,
        );
    }
    let mut ane = Vec::new();
    let mut fns_sorted: Vec<_> = ck.fns.values().cloned().collect();
    fns_sorted.sort_by(|a, b| a.v.name.cmp(&b.v.name));
    for f in &fns_sorted {
        if !f.v.dims.is_empty() {
            continue; // inline-only — generic fns can't be programs
        }
        let has_generic_ty = f
            .v
            .args
            .iter()
            .map(|(_, t)| t)
            .chain(f.v.ret.iter())
            .any(|t| t.v.dt_var.is_some() || t.v.dims.iter().any(|d| matches!(d, Dim::Name(_))));
        if has_generic_ty {
            continue;
        }
        let prog = ck.program_for(f, invariants.clone(), caps.clone(), provenance.clone())?;
        ane.push((f.v.name.clone(), prog));
    }
    let host = crate::hostck::check(
        p, &hostfns, &externs, &structs, &enums, &caps, &ck, &ane, &tables,
    )?;
    let organism = hostfns.iter().any(|f| f.v.name == "main");
    let quantum = if crate::quantum::uses_quantum(&host) {
        Some(crate::quantum::lower_quantum(&host).map_err(|msg| Diag { msg, line: 0, col: 0 })?)
    } else {
        None
    };
    Ok(Checked {
        ane,
        host: Some(host),
        quantum,
        organism,
        invariants,
        caps,
    })
}

/// typecheck a whole program → concrete TProgram.
pub fn check(p: &Program) -> CResult<TProgram> {
    let (mut ck, invariants, caps, provenance, _hostfns, _externs, _structs, _enums, _tables) =
        collect(p)?;
    let main = ck.fns.get("main").cloned().ok_or(()).map_err(|_| Diag {
        msg: "no `fn main` — a coyote program needs an entry".into(),
        line: 0,
        col: 0,
    })?;
    // bind main's args to `io in` decls
    let ins: Vec<&(String, IoDir, CTy)> =
        ck.ios.iter().filter(|(_, d, _)| *d == IoDir::In).collect();
    if ins.len() != main.v.args.len() {
        return diag(
            format!(
                "main takes {} args but {} `io in` declared",
                main.v.args.len(),
                ins.len()
            ),
            main.line,
            main.col,
        );
    }
    let mut dims = Dims::new();
    let mut env = Env::new();
    let mut arg_ports = Vec::new();
    for ((an, aty), (ion, _, ict)) in main.v.args.iter().zip(ins.iter()) {
        unify(&mut dims, &aty.v, ict, aty.line, aty.col)?;
        // env name is the fn's arg name; io name is the mil port name — the
        // lowerer maps arg name → io port.
        env.insert(an.v.clone(), ict.clone());
        arg_ports.push((an.v.clone(), ion.clone()));
    }
    let mut tparams = Vec::new();
    let mut pdims = Dims::new();
    // deterministic param order — the mil signature and blob set must
    // be reproducible across runs.
    let mut sorted: Vec<_> = ck.params.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    for (n, (q, t, s)) in sorted {
        let ct = resolve_ty(&mut pdims, t, 0, 0)?;
        tparams.push(TParam {
            name: n.clone(),
            qual: *q,
            ty: ct,
            src: s.clone(),
        });
    }
    // main sees param types under its own dim env
    for (n, (_, t, _)) in ck.params.clone() {
        if let Ok(ct) = resolve_ty(&dims, &t, 0, 0) {
            env.insert(n, ct);
        }
    }
    let mut letmap = HashMap::new();
    let (body, last) = ck.body(&main.v.body, &mut env, &mut dims, 0, &mut letmap)?;
    let ret = last.ok_or(()).map_err(|_| Diag {
        msg: "main must end in a result expression".into(),
        line: main.line,
        col: main.col,
    })?;
    let outs: Vec<&(String, IoDir, CTy)> =
        ck.ios.iter().filter(|(_, d, _)| *d == IoDir::Out).collect();
    if let Some((_, _, oct)) = outs.first() {
        if oct.dims != ret.ty.dims {
            return diag(
                format!(
                    "main returns {} but `io out` declares {}",
                    ret.ty.show(),
                    oct.show()
                ),
                main.line,
                main.col,
            );
        }
    }
    // state blocks → flat field tensors: (key `kv.k`, port `kv_k`, ty) —
    // only fields the body touches (same instancing rule as program_for).
    let mut states = Vec::new();
    let mut snames: Vec<_> = ck.states.iter().collect();
    snames.sort_by(|a, b| a.0.cmp(b.0));
    for (sname, fields) in snames {
        for (fname, fty) in fields {
            if !ck.used_states.contains(&(sname.clone(), fname.clone())) {
                continue;
            }
            let ct = resolve_ty(&Dims::new(), fty, 0, 0)?;
            states.push((format!("{sname}.{fname}"), format!("{sname}_{fname}"), ct));
        }
    }
    Ok(TProgram {
        ios: ck.ios,
        params: tparams,
        invariants,
        caps,
        provenance,
        arg_ports,
        body,
        target: main.v.target,
        site: main.v.site,
        ret,
        states,
    })
}
