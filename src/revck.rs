//! revck — the reversibility checker.
//!
//! `rev fn` bodies are validated here before typeck lowers them: every
//! state update must be bijective, control flow must be dual-branch,
//! and `uncall`/`inv` targets must themselves be reversible. Same shape
//! as `hostck` — a checker that makes irreversible programs
//! unrepresentable. Spec: `coyote-apple/REV_SPEC.md`.

use std::collections::{HashMap, HashSet};

use crate::ast::{
    sp, AssignOp, BinOp, Decl, DType, Expr, Fn, HFn, HTy, Index, Pat, Program, Sp, Stmt, Target,
    UnOp,
};
use crate::{diag, CResult, Diag};

/// reversible update ops — each is bijective in the LHS for fixed RHS.
fn rev_op(op: AssignOp) -> bool {
    matches!(op, AssignOp::Add | AssignOp::Sub | AssignOp::Xor)
}

fn op_text(op: AssignOp) -> &'static str {
    match op {
        AssignOp::Set => "=",
        AssignOp::Add => "+=",
        AssignOp::Sub => "-=",
        AssignOp::Mul => "*=",
        AssignOp::Div => "/=",
        AssignOp::Xor => "^=",
    }
}

/// what a name is allowed to do inside a `rev fn`.
#[derive(Clone, Copy, PartialEq)]
enum Bind {
    /// fn parameter — immutable input, preserved for the inverse.
    Param,
    /// `let` — SSA binding, bound exactly once.
    Let,
    /// `var` — mutable cell; may only change via reversible updates.
    Var,
    /// bounded loop counter — a mutable local whose deterministic trip
    /// count is statically known (constant init/step/bound). It is not part
    /// of the returned state; the inverse replays the trip count backward.
    Counter,
}

/// Maximum trip count admitted for a reversible loop. The old 65_536
/// cutoff was arbitrary; proofs unroll bounded loops and the emitter has
/// an explicit work bound, so the language cap is now one million trips.
pub const MAX_REV_LOOP_TRIPS: i64 = 1_000_000;

/// --- i64 tensor rung: statically lowerable expression class -------------
///
/// `rev fn`s over static-shape i64 tensors lower elementwise to gates
/// (see coyote-apple's i64 tensor pass). The class is deliberately
/// narrow so bijectivity — and zero garbage — stay statically
/// provable: elementwise add/sub/and/or, multiplication/division only
/// by constants (int literals or frozen params), matmul only by a
/// frozen param matrix, shifts by constants. Indexed stores remain
/// banned by the general v1 discipline above.
fn i64_const_side(e: &Expr, params: &HashSet<String>) -> bool {
    match e {
        Expr::Int(_) => true,
        Expr::Ident(n) => params.contains(n.as_str()),
        _ => false,
    }
}

fn i64_expr_ok(e: &Sp<Expr>, params: &HashSet<String>) -> CResult<()> {
    let (l, c) = (e.line, e.col);
    match &e.v {
        Expr::Ident(_) | Expr::Int(_) => Ok(()),
        Expr::Unary(UnOp::Neg, a) => i64_expr_ok(a, params),
        Expr::Bin(op, a, b) => match op {
            BinOp::Add | BinOp::Sub | BinOp::And | BinOp::Or => {
                i64_expr_ok(a, params)?;
                i64_expr_ok(b, params)
            }
            BinOp::Mul => {
                if !i64_const_side(&a.v, params) && !i64_const_side(&b.v, params) {
                    return diag(
                        "i64 tensor rung: `*` needs a constant operand (literal or frozen param) — tensor×tensor multiplication is outside the lowering class",
                        l,
                        c,
                    );
                }
                i64_expr_ok(a, params)?;
                i64_expr_ok(b, params)
            }
            BinOp::Div => {
                if !i64_const_side(&b.v, params) {
                    return diag(
                        "i64 tensor rung: `/` needs a constant divisor (power-of-two at lowering)",
                        l,
                        c,
                    );
                }
                i64_expr_ok(a, params)?;
                i64_expr_ok(b, params)
            }
            BinOp::MatMul => {
                match &a.v {
                    Expr::Ident(n) if params.contains(n.as_str()) => {}
                    _ => {
                        return diag(
                            "i64 tensor rung: matmul lhs must be a frozen param matrix",
                            l,
                            c,
                        )
                    }
                }
                i64_expr_ok(b, params)
            }
            other => diag(
                format!("i64 tensor rung: operator {other:?} is outside the lowering class"),
                l,
                c,
            ),
        },
        Expr::Call(name, args, named) => {
            if (name.as_str() == "shl" || name.as_str() == "shr")
                && args.len() == 2
                && named.is_empty()
            {
                if !i64_const_side(&args[1].v, params) {
                    return diag(
                        format!("i64 tensor rung: `{name}` amount must be a constant"),
                        l,
                        c,
                    );
                }
                i64_expr_ok(&args[0], params)?;
                i64_expr_ok(&args[1], params)
            } else {
                diag(
                    format!("i64 tensor rung: call `{name}` is outside the lowering class"),
                    l,
                    c,
                )
            }
        }
        Expr::Index(_, _) => diag(
            "i64 tensor rung: indexing is outside the lowering class — use matmul by a frozen param instead (stores and gathers stay banned)",
            l,
            c,
        ),
        other => diag(
            format!("i64 tensor rung: {other:?} is outside the lowering class"),
            l,
            c,
        ),
    }
}

fn i64_stmts_ok(stmts: &[Sp<Stmt>], params: &HashSet<String>) -> CResult<()> {
    for s in stmts {
        match &s.v {
            Stmt::Let { expr, .. } => i64_expr_ok(expr, params)?,
            Stmt::Assign { expr, .. } => i64_expr_ok(expr, params)?,
            Stmt::RevIf {
                test,
                assertion,
                then,
                els,
            } => {
                i64_expr_ok(test, params)?;
                i64_expr_ok(assertion, params)?;
                i64_stmts_ok(then, params)?;
                i64_stmts_ok(els, params)?;
            }
            Stmt::For { lo, hi, body, .. } => {
                i64_expr_ok(lo, params)?;
                i64_expr_ok(hi, params)?;
                i64_stmts_ok(body, params)?;
            }
            Stmt::While { cond, body } => {
                i64_expr_ok(cond, params)?;
                i64_stmts_ok(body, params)?;
            }
            Stmt::Match { expr, arms } => {
                i64_expr_ok(expr, params)?;
                for (_, body) in arms {
                    i64_stmts_ok(body, params)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// entry point — called from `typeck::check_all` before lowering.
pub fn check(p: &Program) -> CResult<()> {
    // frozen param names — the i64 tensor class folds matmul matrices
    // and const operands from exactly this set.
    let params: HashSet<String> = p
        .decls
        .iter()
        .filter_map(|d| match d {
            Decl::Param { name, .. } => Some(name.v.clone()),
            _ => None,
        })
        .collect();
    // fn table: name → (target, arity) for `uncall`/`inv` resolution.
    let mut fns: HashMap<&str, (Target, usize)> = HashMap::new();
    for d in &p.decls {
        if let Decl::Fn(f) = d {
            fns.insert(f.v.name.as_str(), (f.v.target, f.v.args.len()));
        }
    }
    // rev-host table: name → declaration. Composition
    // (`x = g(x, ...)` / `x = uncall g(x, ...)`) may only call a
    // `rev host fn`, so the callee is known reversible by construction.
    let mut hrev: HashMap<&str, &HFn> = HashMap::new();
    for d in &p.decls {
        if let Decl::HostFn(f) = d {
            if f.v.rev {
                hrev.insert(f.v.name.as_str(), &f.v);
            }
        }
    }
    // struct table: name → (field name, field type) in decl order —
    // `rev host fn` struct-state checks need it for the var↔field
    // bijection and for checking struct-state composition.
    let structs: HashMap<String, Vec<(String, HTy)>> = p
        .decls
        .iter()
        .filter_map(|d| match d {
            Decl::Struct { name, fields, .. } => Some((
                name.v.clone(),
                fields
                    .iter()
                    .map(|(n, t)| (n.v.clone(), t.v.clone()))
                    .collect(),
            )),
            _ => None,
        })
        .collect();
    for d in &p.decls {
        match d {
            Decl::Fn(f) => {
                if f.v.target != Target::Rev {
                    if f.v.inv.is_some() {
                        return diag(
                            format!("`inv` clause on `{}` — only `rev fn`s have inverses", f.v.name),
                            f.line,
                            f.col,
                        );
                    }
                    continue;
                }
                check_fn(&f.v, &fns, &params)?;
            }
            Decl::HostFn(f) => {
                if f.v.rev {
                    check_hfn(&f.v, &structs, &hrev)?;
                }
            }
            _ => continue,
        }
        let Decl::Fn(f) = d else { continue };
        if f.v.target != Target::Rev {
            continue;
        }
        if let Some(inv) = &f.v.inv {
            match fns.get(inv.v.as_str()) {
                Some((Target::Rev, n)) if *n == f.v.args.len() => {}
                Some((Target::Rev, _)) => {
                    return diag(
                        format!(
                            "`inv {}` arity mismatch — the inverse takes the same arguments",
                            inv.v
                        ),
                        inv.line,
                        inv.col,
                    )
                }
                Some(_) => {
                    return diag(
                        format!("`inv {}` must name a `rev fn`", inv.v),
                        inv.line,
                        inv.col,
                    )
                }
                None => {
                    return diag(
                        format!("`inv {}` does not name a function", inv.v),
                        inv.line,
                        inv.col,
                    )
                }
            }
        }
    }
    Ok(())
}

/// `Fn` carries no span of its own — borrow the first arg's, else the
/// first statement's, else the origin.
fn fn_pos(f: &Fn) -> (usize, usize) {
    if let Some((n, _)) = f.args.first() {
        (n.line, n.col)
    } else if let Some(s) = f.body.first() {
        (s.line, s.col)
    } else {
        (0, 0)
    }
}

pub fn const_int(e: &Sp<Expr>) -> Option<i64> {
    match &e.v {
        Expr::Int(n) => Some(*n),
        Expr::Unary(UnOp::Neg, a) => const_int(a).map(|v| -v),
        Expr::Unary(UnOp::Not, a) => const_int(a).map(|v| !v),
        Expr::Bin(BinOp::Add, a, b) => const_int(a)?.checked_add(const_int(b)?),
        Expr::Bin(BinOp::Sub, a, b) => const_int(a)?.checked_sub(const_int(b)?),
        Expr::Bin(BinOp::Mul, a, b) => const_int(a)?.checked_mul(const_int(b)?),
        _ => None,
    }
}

/// Comparison operator in a bounded loop condition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopCmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

fn flip_cmp(c: LoopCmp) -> LoopCmp {
    match c {
        LoopCmp::Lt => LoopCmp::Gt,
        LoopCmp::Le => LoopCmp::Ge,
        LoopCmp::Gt => LoopCmp::Lt,
        LoopCmp::Ge => LoopCmp::Le,
        LoopCmp::Eq | LoopCmp::Ne => c,
    }
}

fn eval_cmp(c: LoopCmp, a: i64, b: i64) -> bool {
    match c {
        LoopCmp::Lt => a < b,
        LoopCmp::Le => a <= b,
        LoopCmp::Gt => a > b,
        LoopCmp::Ge => a >= b,
        LoopCmp::Eq => a == b,
        LoopCmp::Ne => a != b,
    }
}

/// Recognise a bounded loop condition `counter <op> constant` (or the
/// flipped form) and return the counter name, comparison and bound.
pub fn loop_condition(cond: &Sp<Expr>) -> Option<(String, LoopCmp, i64)> {
    let Expr::Bin(op, a, b) = &cond.v else {
        return None;
    };
    let cmp = match op {
        BinOp::Lt => LoopCmp::Lt,
        BinOp::Le => LoopCmp::Le,
        BinOp::Gt => LoopCmp::Gt,
        BinOp::Ge => LoopCmp::Ge,
        BinOp::Eq => LoopCmp::Eq,
        BinOp::Ne => LoopCmp::Ne,
        _ => return None,
    };
    match (&a.v, &b.v) {
        (Expr::Ident(n), _) => {
            let bound = const_int(b)?;
            Some((n.clone(), cmp, bound))
        }
        (_, Expr::Ident(n)) => {
            let bound = const_int(a)?;
            Some((n.clone(), flip_cmp(cmp), bound))
        }
        _ => None,
    }
}

/// Find the single loop-counter update in a `while` body. The update
/// must be `counter += <literal>` or `counter -= <literal>` and the body
/// must contain exactly one update to that counter, at the end, so the
/// state updates run with a well-defined counter time-slice.
pub fn loop_counter_step(
    body: &[Sp<Stmt>],
    counter: &str,
) -> Result<(i64, usize), String> {
    let mut found: Option<(i64, usize)> = None;
    for (i, s) in body.iter().enumerate() {
        if let Stmt::Assign { name, op, expr } = &s.v {
            if name.v == counter {
                if found.is_some() {
                    return Err(format!(
                        "loop counter `{counter}` is updated more than once in the loop body"
                    ));
                }
                let step = match (&expr.v, op) {
                    (Expr::Int(k), AssignOp::Add) => *k,
                    (Expr::Int(k), AssignOp::Sub) => -*k,
                    _ => {
                        return Err(format!(
                            "loop counter `{counter}` needs a literal `+= k` or `-= k` step"
                        ))
                    }
                };
                if step == 0 {
                    return Err(format!("loop counter `{counter}` has a zero step"));
                }
                found = Some((step, i));
            }
        }
    }
    let Some((step, idx)) = found else {
        return Err(format!("loop condition reads `{counter}` but the body never updates it"));
    };
    if idx + 1 != body.len() {
        return Err(format!(
            "loop counter `{counter}` update must be the last statement of the loop body"
        ));
    }
    Ok((step, idx))
}

/// Expand a context-dispatched `match` into nested dual-branch `RevIf`s.
/// Only literal arms (int/bool) and a final wildcard are accepted here;
/// this is the exact form both the gate emitter and the reference
/// lowering use. Returns `None` for patterns outside that subset.
///
/// The generated assertions are the dispatch predicates themselves, which
/// are context-only (checked by `revck`), so each nested `fi` is a valid
/// reversible test with no state-dependent assertion.
pub fn expand_match_to_revif(
    scrut: &Sp<Expr>,
    arms: &[(Pat, Vec<Sp<Stmt>>)],
    l: usize,
    c: usize,
) -> Option<Stmt> {
    if arms.is_empty() {
        return None;
    }
    let (last_pat, last_body) = arms.last()?;
    let is_wild = |p: &Pat| matches!(p, Pat::Wildcard(..));
    if !is_wild(last_pat) {
        return None;
    }
    let mut acc: Vec<Sp<Stmt>> = last_body.clone();
    for (pat, body) in arms[..arms.len() - 1].iter().rev() {
        let mut lits: Vec<Sp<Expr>> = Vec::new();
        fn collect_lits(p: &Pat, out: &mut Vec<Sp<Expr>>) -> bool {
            match p {
                Pat::LitInt(n) => {
                    out.push(sp(Expr::Int(*n), 0, 0));
                    true
                }
                Pat::LitBool(b) => {
                    out.push(sp(Expr::Bool(*b), 0, 0));
                    true
                }
                Pat::Or(ps) => ps.iter().all(|q| collect_lits(q, out)),
                _ => false,
            }
        }
        if lits.is_empty() && !collect_lits(pat, &mut lits) {
            return None;
        }
        let mut cond: Option<Sp<Expr>> = None;
        for lit in lits {
            let eq = sp(
                Expr::Bin(BinOp::Eq, Box::new(scrut.clone()), Box::new(lit)),
                l,
                c,
            );
            cond = Some(match cond {
                Some(prev) => sp(Expr::Bin(BinOp::Or, Box::new(prev), Box::new(eq)), l, c),
                None => eq,
            });
        }
        let test = cond?;
        let els = acc.clone();
        let fi = Stmt::RevIf {
            test: test.clone(),
            assertion: test,
            then: body.clone(),
            els,
        };
        acc = vec![sp(fi, l, c)];
    }
    let mut stmts = acc;
    if stmts.len() == 1 {
        Some(stmts.remove(0).v)
    } else if arms.len() == 1 {
        // A single wildcard arm with a multi-statement body is just the body
        // wrapped in a trivial dual conditional (ensures a Stmt result).
        Some(Stmt::RevIf {
            test: sp(Expr::Bool(true), l, c),
            assertion: sp(Expr::Bool(true), l, c),
            then: stmts,
            els: vec![sp(Stmt::Expr(sp(Expr::Bool(true), l, c)), l, c)],
        })
    } else {
        None
    }
}

/// Compute the exact trip count of a bounded `while` loop for a constant
/// initial counter value and step. Returns `(trips, final_counter)`.
pub fn loop_trips(
    cmp: LoopCmp,
    init: i64,
    bound: i64,
    step: i64,
) -> Result<(usize, i64), String> {
    if step == 0 {
        return Err("loop step is zero".into());
    }
    let mut cur = init;
    let mut trips: usize = 0;
    while eval_cmp(cmp, cur, bound) {
        trips += 1;
        if trips as i64 > MAX_REV_LOOP_TRIPS {
            return Err(format!(
                "loop trip count exceeds the bounded fragment limit ({MAX_REV_LOOP_TRIPS})"
            ));
        }
        cur = cur.checked_add(step).ok_or_else(|| "loop counter overflow".to_string())?;
    }
    Ok((trips, cur))
}

/// Static tensor shape and index checks for tensor `rev fn`s. The shape
/// is part of the type; constant indices must stay inside every known
/// dimension and dynamic indices are rejected fail-closed.
fn check_shape_index(stmts: &[Sp<Stmt>], dims: &mut HashMap<String, Vec<i64>>) -> CResult<()> {
    fn walk_expr(
        e: &Sp<Expr>,
        dims: &HashMap<String, Vec<i64>>,
    ) -> CResult<()> {
        match &e.v {
            Expr::Index(base, idxs) => {
                walk_expr(base, dims)?;
                let known = match &base.v {
                    Expr::Ident(n) => dims.get(n),
                    _ => None,
                };
                if let Some(d) = known {
                    if idxs.len() > d.len() {
                        return diag(
                            format!(
                                "shape check: {} indices applied to a {}-dimensional tensor",
                                idxs.len(),
                                d.len()
                            ),
                            e.line,
                            e.col,
                        );
                    }
                    for (k, ix) in idxs.iter().enumerate() {
                        let dk = d[k];
                        match &ix.v {
                            Index::Expr(x) => {
                                walk_expr(x, dims)?;
                                let Some(v) = const_int(x) else {
                                    return diag(
                                        "index check: tensor index must be a constant integer in a rev fn (static bounds required)",
                                        x.line,
                                        x.col,
                                    );
                                };
                                if v < 0 || v >= dk {
                                    return diag(
                                        format!("index check: index {v} out of bounds for dimension {k} of size {dk}"),
                                        x.line,
                                        x.col,
                                    );
                                }
                            }
                            Index::Range(a, b) => {
                                let mut lo = 0i64;
                                let mut hi = dk;
                                if let Some(a) = a {
                                    walk_expr(a, dims)?;
                                    let Some(v) = const_int(a) else {
                                        return diag(
                                            "index check: slice bound must be a constant integer in a rev fn",
                                            a.line,
                                            a.col,
                                        );
                                    };
                                    lo = v;
                                }
                                if let Some(b) = b {
                                    walk_expr(b, dims)?;
                                    let Some(v) = const_int(b) else {
                                        return diag(
                                            "index check: slice bound must be a constant integer in a rev fn",
                                            b.line,
                                            b.col,
                                        );
                                    };
                                    hi = v;
                                }
                                if lo < 0 || hi > dk || lo > hi {
                                    return diag(
                                        format!("index check: slice {lo}..{hi} out of bounds for dimension {k} of size {dk}"),
                                        e.line,
                                        e.col,
                                    );
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            Expr::Unary(_, x) | Expr::Transpose(x) | Expr::Try(x) => walk_expr(x, dims),
            Expr::Bin(_, a, b) => {
                walk_expr(a, dims)?;
                walk_expr(b, dims)
            }
            Expr::Call(_, args, named) => {
                for a in args {
                    walk_expr(a, dims)?;
                }
                for (_, a) in named {
                    walk_expr(a, dims)?;
                }
                Ok(())
            }
            Expr::Uncall(_, args) => {
                for a in args {
                    walk_expr(a, dims)?;
                }
                Ok(())
            }
            Expr::VecLit(v) => {
                for x in v {
                    walk_expr(x, dims)?;
                }
                Ok(())
            }
            Expr::MapLit(v) => {
                for (k, x) in v {
                    walk_expr(k, dims)?;
                    walk_expr(x, dims)?;
                }
                Ok(())
            }
            Expr::StructLit(_, v) => {
                for (_, x) in v {
                    walk_expr(x, dims)?;
                }
                Ok(())
            }
            Expr::Field(x, _) => walk_expr(x, dims),
            _ => Ok(()),
        }
    }
    for s in stmts {
        match &s.v {
            Stmt::Let { name, expr, .. } => {
                walk_expr(expr, dims)?;
                if let Expr::Ident(src) = &expr.v {
                    if let Some(d) = dims.get(src).cloned() {
                        dims.insert(name.v.clone(), d);
                    }
                }
            }
            Stmt::Assign { expr, .. } | Stmt::Expr(expr) => walk_expr(expr, dims)?,
            Stmt::If { cond, then, els } => {
                walk_expr(cond, dims)?;
                check_shape_index(then, dims)?;
                check_shape_index(els, dims)?;
            }
            Stmt::RevIf { test, assertion, then, els } => {
                walk_expr(test, dims)?;
                walk_expr(assertion, dims)?;
                check_shape_index(then, dims)?;
                check_shape_index(els, dims)?;
            }
            Stmt::Swap { left, right } => {
                walk_expr(left, dims)?;
                walk_expr(right, dims)?;
            }
            Stmt::Return(Some(e)) => walk_expr(e, dims)?,
            _ => {}
        }
    }
    Ok(())
}

fn check_fn(
    f: &Fn,
    fns: &HashMap<&str, (Target, usize)>,
    params: &HashSet<String>,
) -> CResult<()> {
    let mut dims: HashMap<String, Vec<i64>> = HashMap::new();
    for (name, ty) in &f.args {
        if !ty.v.dims.is_empty() {
            let mut ds = Vec::new();
            for d in &ty.v.dims {
                match d {
                    crate::ast::Dim::Lit(v) => ds.push(*v),
                    crate::ast::Dim::Name(s) => {
                        return diag(
                            format!(
                                "shape check: tensor argument `{}` uses symbolic dimension `{s}` — fixed-shape tensor arguments are required",
                                name.v
                            ),
                            name.line,
                            name.col,
                        );
                    }
                }
            }
            dims.insert(name.v.clone(), ds);
        }
    }
    check_shape_index(&f.body, &mut dims)?;
    // i64 tensor rung: bodies must stay inside the statically
    // lowerable expression class (see i64_expr_ok).
    if let Some((_, sty)) = f.args.first() {
        if sty.v.dt == DType::I64 && sty.v.dt_var.is_none() {
            i64_stmts_ok(&f.body, params)?;
        }
    }
    // ---------- v1 signature discipline ----------
    // `rev fn f(state: T, ctx...) -> T` — first arg is the bijective
    // state thread, remaining args are context (keys/nonces) passed
    // through to the inverse. Exactly one `var` accumulates the
    // trajectory; it must init as `var v = <state arg>` and the tail
    // must return it. Lets may only capture params/ctx/other lets —
    // anything time-dependent breaks the mirrored re-evaluation the
    // inverse relies on (see REVERSIBLE.md Phase-3 notes).
    if f.args.is_empty() {
        let (l, c) = fn_pos(f);
        return diag(
            "`rev fn` needs a state argument — `rev fn f(state: T, ctx...) -> T`",
            l,
            c,
        );
    }
    let state_arg = f.args[0].0.v.clone();
    match &f.ret {
        Some(r) if r.v == f.args[0].1.v => {}
        _ => {
            let (l, c) = fn_pos(f);
            return diag(
                "`rev fn` must return the state type — the inverse maps output back to state",
                l,
                c,
            )
        }
    }
    // exactly one state var, seeded by identity from the state arg.
    // Additional mutable locals are allowed only as bounded loop counters
    // with a literal initial value (the inverse replays them statically).
    let mut var_name: Option<String> = None;
    let mut counters: HashSet<String> = HashSet::new();
    for s in &f.body {
        if let Stmt::Let {
            name,
            mutable,
            expr,
            ..
        } = &s.v
        {
            if *mutable {
                if matches!(&expr.v, Expr::Ident(n) if *n == state_arg) {
                    if var_name.is_some() {
                        return diag(
                            "`rev fn` v1 supports a single state thread — one state state `var`",
                            s.line,
                            s.col,
                        );
                    }
                    var_name = Some(name.v.clone());
                } else if const_int(expr).is_some() && state_arg != name.v && counters.insert(name.v.clone()) {
                    // bounded loop counter — not part of the returned state
                } else {
                    return diag(
                        format!(
                            "mutable local `{}` is not the state thread or a constant loop counter",
                            name.v
                        ),
                        expr.line,
                        expr.col,
                    );
                }
            }
        }
    }
    let Some(vname) = var_name else {
        let (l, c) = fn_pos(f);
        return diag(
            "`rev fn` needs a mutable state thread — declare `var v = <state arg>`",
            l,
            c,
        );
    };
    // per-statement capture rules
    let mut tail_ok = false;
    for (i, s) in f.body.iter().enumerate() {
        let is_last = i + 1 == f.body.len();
        match &s.v {
            Stmt::Let {
                name, mutable, expr, ..
            } => {
                if !*mutable {
                    let mut fv = HashSet::new();
                    free_vars(expr, &mut fv);
                    if fv.contains(&state_arg) || fv.contains(&vname) {
                        return diag(
                            "`let` in `rev fn` may not capture the state arg or state var — lets must be pure functions of params, ctx args, and other lets",
                            name.line,
                            name.col,
                        );
                    }
                }
            }
            Stmt::Assign { name, op, expr } => {
                if counters.contains(&name.v) {
                    if !matches!(op, AssignOp::Add | AssignOp::Sub)
                        || const_int(expr).is_none()
                    {
                        return diag(
                            format!(
                                "loop counter `{}` only supports a literal `+= k` / `-= k` step",
                                name.v
                            ),
                            name.line,
                            name.col,
                        );
                    }
                } else if name.v != vname {
                    return diag(
                        format!(
                            "`rev fn` v1: updates must target `{vname}` — the single state thread"
                        ),
                        name.line,
                        name.col,
                    );
                } else {
                    let mut fv = HashSet::new();
                    free_vars(expr, &mut fv);
                    if fv.contains(&state_arg) {
                        return diag(
                            "update RHS may not read the state arg — in the inverse it is the output, not an input",
                            name.line,
                            name.col,
                        );
                    }
                }
            }
            Stmt::Swap { .. } => {
                return diag(
                    "`<=>` needs two state threads — `rev fn` v1 supports one",
                    s.line,
                    s.col,
                )
            }
            Stmt::Expr(e) => {
                if is_last {
                    tail_ok = matches!(&e.v, Expr::Ident(n) if *n == vname);
                }
            }
            _ => {}
        }
    }
    if !tail_ok {
        let (l, c) = fn_pos(f);
        return diag(
            format!("`rev fn` must end by returning the state var — tail should be `{vname}`"),
            l,
            c,
        );
    }
    // ---------- per-statement legality walk ----------
    let mut env: HashMap<String, Bind> = HashMap::new();
    for (n, _) in &f.args {
        env.insert(n.v.clone(), Bind::Param);
    }
    let mut counter_vals: HashMap<String, i64> = HashMap::new();
    for s in &f.body {
        if let Stmt::Let {
            name,
            mutable: true,
            expr,
            ..
        } = &s.v
        {
            if counters.contains(&name.v) {
                if let Some(v) = const_int(expr) {
                    counter_vals.insert(name.v.clone(), v);
                }
            }
        }
    }
    for s in &f.body {
        stmt(s, &mut env, fns, 0, &counters, &counter_vals, &state_arg)?;
    }
    Ok(())
}

fn stmt(
    s: &Sp<Stmt>,
    env: &mut HashMap<String, Bind>,
    fns: &HashMap<&str, (Target, usize)>,
    loop_depth: usize,
    counters: &HashSet<String>,
    counter_vals: &HashMap<String, i64>,
    state_arg: &str,
) -> CResult<()> {
    match &s.v {
        Stmt::Let {
            name, mutable, expr, ..
        } => {
            if env.contains_key(&name.v) {
                return diag(
                    format!(
                        "`{}` is already bound — reversible code never rebinds a name",
                        name.v
                    ),
                    name.line,
                    name.col,
                );
            }
            expr_ok(expr)?;
            let bind = if *mutable {
                if counters.contains(&name.v) {
                    Bind::Counter
                } else {
                    Bind::Var
                }
            } else {
                Bind::Let
            };
            env.insert(name.v.clone(), bind);
            Ok(())
        }
        Stmt::Assign { name, op, expr } => {
            match env.get(&name.v) {
                Some(Bind::Counter) => {
                    if !matches!(op, AssignOp::Add | AssignOp::Sub)
                        || const_int(expr).is_none()
                    {
                        return diag(
                            format!(
                                "loop counter `{}` only supports a literal `+= k` / `-= k` step",
                                name.v
                            ),
                            name.line,
                            name.col,
                        );
                    }
                    return Ok(());
                }
                Some(Bind::Var) => {}
                Some(_) => {
                    return diag(
                        format!(
                            "`{}` is not mutable — reversible updates need a `var` binding",
                            name.v
                        ),
                        name.line,
                        name.col,
                    )
                }
                None => {
                    return diag(
                        format!("`{}` is unbound", name.v),
                        name.line,
                        name.col,
                    )
                }
            }
            if !rev_op(*op) {
                return diag(
                    format!(
                        "`{}{}` is not a reversible update — `rev fn` allows +=, -=, ^= only",
                        name.v,
                        op_text(*op)
                    ),
                    name.line,
                    name.col,
                );
            }
            // Janus rule: the LHS must not occur in its own RHS —
            // `x op= e` is bijective in x only when e is independent of x.
            let mut fv = HashSet::new();
            free_vars(expr, &mut fv);
            if fv.contains(&name.v) {
                return diag(
                    format!(
                        "`{}` appears in its own update — the RHS must not depend on the LHS",
                        name.v
                    ),
                    name.line,
                    name.col,
                );
            }
            expr_ok(expr)
        }
        Stmt::Swap { left, right } => {
            for e in [left, right] {
                match &e.v {
                    Expr::Ident(n) => match env.get(n) {
                        Some(Bind::Var) => {}
                        _ => {
                            return diag(
                                format!(
                                    "`{n}` in `<=>` must be a mutable `var` — swap exchanges two cells"
                                ),
                                e.line,
                                e.col,
                            )
                        }
                    },
                    _ => {
                        return diag(
                            "`<=>` operands must be plain variable names",
                            e.line,
                            e.col,
                        )
                    }
                }
            }
            Ok(())
        }
        Stmt::RevIf {
            test,
            assertion,
            then,
            els,
        } => {
            if els.is_empty() {
                return diag(
                    "reversible `if` requires an `else` branch — both directions must be defined",
                    s.line,
                    s.col,
                );
            }
            expr_ok(test)?;
            expr_ok(assertion)?;
            // each branch is checked against a copy of the incoming env;
            // new bindings inside a branch do not escape the merge.
            let mut tenv = env.clone();
            for st in then {
                stmt(st, &mut tenv, fns, loop_depth, counters, counter_vals, state_arg)?;
            }
            let mut eenv = env.clone();
            for st in els {
                stmt(st, &mut eenv, fns, loop_depth, counters, counter_vals, state_arg)?;
            }
            Ok(())
        }
        Stmt::Uncall { name, args } => match fns.get(name.v.as_str()) {
            Some((Target::Rev, n)) if *n == args.len() => {
                for a in args {
                    expr_ok(a)?;
                }
                Ok(())
            }
            Some((Target::Rev, _)) => diag(
                format!(
                    "`uncall {}` arity mismatch — the inverse takes the same arguments",
                    name.v
                ),
                name.line,
                name.col,
            ),
            Some(_) => diag(
                format!("`uncall {}` — only `rev fn`s have inverses", name.v),
                name.line,
                name.col,
            ),
            None => diag(
                format!("`uncall {}` — unknown function", name.v),
                name.line,
                name.col,
            ),
        },
        Stmt::Expr(e) => expr_ok(e),
        Stmt::If { .. } => diag(
            "plain `if` is irreversible — use `if .. else .. fi <assert>`",
            s.line,
            s.col,
        ),
        Stmt::Match { expr, arms } => {
            expr_ok(expr)?;
            // A match is reversible when its dispatch value is independent
            // of the state thread: the same arm is selected in forward and
            // inverse execution for fixed context. Each arm body must itself
            // be reversible. A wildcard (or exhaustive arms) is required so
            // the dispatch has no undefined fall-through.
            let mut fv = HashSet::new();
            free_vars(expr, &mut fv);
            let touches_state = fv.contains(state_arg)
                || env
                    .iter()
                    .any(|(n, b)| matches!(b, Bind::Var) && fv.contains(n));
            if touches_state {
                return diag(
                    "`match` in `rev fn` must dispatch on context, not the mutable state thread",
                    s.line,
                    s.col,
                );
            }
            let has_wild = arms.iter().any(|(p, _)| matches!(p, Pat::Wildcard(..)));
            if arms.is_empty() || !has_wild {
                return diag(
                    "`match` in `rev fn` needs a wildcard arm (or exhaustive dispatch) so the inverse is total",
                    s.line,
                    s.col,
                );
            }
            for (_, body) in arms {
                let mut benv = env.clone();
                for st in body {
                    stmt(st, &mut benv, fns, loop_depth, counters, counter_vals, state_arg)?;
                }
            }
            Ok(())
        }
        Stmt::For { var, lo, hi, body } => {
            expr_ok(lo)?;
            expr_ok(hi)?;
            let (Some(a), Some(b)) = (const_int(lo), const_int(hi)) else {
                return diag(
                    "`for` in `rev fn` needs compile-time constant bounds",
                    s.line,
                    s.col,
                );
            };
            if b < a {
                return diag("`for` bounds are empty or reversed (hi < lo)", s.line, s.col);
            }
            if b - a > MAX_REV_LOOP_TRIPS {
                return diag(
                    format!("`for` trip count exceeds the bounded fragment limit ({MAX_REV_LOOP_TRIPS})"),
                    s.line,
                    s.col,
                );
            }
            if env.contains_key(&var.v) || var.v == state_arg {
                return diag(
                    format!("loop variable `{}` shadows an existing binding", var.v),
                    var.line,
                    var.col,
                );
            }
            let mut benv = env.clone();
            benv.insert(var.v.clone(), Bind::Let);
            for st in body {
                stmt(st, &mut benv, fns, loop_depth + 1, counters, counter_vals, state_arg)?;
            }
            Ok(())
        }
        Stmt::While { cond, body } => {
            expr_ok(cond)?;
            let Some((counter, cmp, bound)) = loop_condition(cond) else {
                return diag(
                    "`while` in `rev fn` needs a bounded counter condition `i < constant`",
                    s.line,
                    s.col,
                );
            };
            if env.get(&counter) != Some(&Bind::Counter) {
                return diag(
                    format!("`while` counter `{counter}` must be a `var` declared with a constant initializer"),
                    cond.line,
                    cond.col,
                );
            }
            let Some(init) = counter_vals.get(&counter).copied() else {
                return diag(
                    format!("`while` counter `{counter}` has no constant initializer"),
                    cond.line,
                    cond.col,
                );
            };
            let (step, _) = loop_counter_step(body, &counter).map_err(|e| Diag {
                msg: e,
                line: s.line,
                col: s.col,
            })?;
            loop_trips(cmp, init, bound, step).map_err(|e| Diag {
                msg: e,
                line: s.line,
                col: s.col,
            })?;
            let mut benv = env.clone();
            if !body.is_empty() {
                for st in &body[..body.len() - 1] {
                    stmt(st, &mut benv, fns, loop_depth + 1, counters, counter_vals, state_arg)?;
                }
            }
            Ok(())
        }
        Stmt::Break | Stmt::Continue => diag(
            "`break`/`continue` make loop exit data-dependent; use a bounded counter loop with `if .. else .. fi` instead",
            s.line,
            s.col,
        ),
        Stmt::Return(_) => diag(
            "`return` is not allowed in `rev fn` — the tail expression is the result",
            s.line,
            s.col,
        ),
        Stmt::Store { .. } => diag(
            "field/store targets are not reversible",
            s.line,
            s.col,
        ),
    }
}

/// expressions are pure — they may read any binding but never mutate.
/// v1 rejects only nondeterministic builtins; the oracle is the gate
/// for everything else (fp exactness, domain coverage).
fn expr_ok(e: &Sp<Expr>) -> CResult<()> {
    match &e.v {
        Expr::Call(name, args, named) => {
            if matches!(name.as_str(), "rand" | "random" | "time" | "now" | "uuid") {
                return diag(
                    format!("`{name}()` is nondeterministic — reversible code must replay exactly"),
                    e.line,
                    e.col,
                );
            }
            for a in args {
                expr_ok(a)?;
            }
            for (_, a) in named {
                expr_ok(a)?;
            }
        }
        Expr::Unary(_, x) | Expr::Transpose(x) | Expr::Try(x) => expr_ok(x)?,
        Expr::Bin(_, a, b) => {
            expr_ok(a)?;
            expr_ok(b)?;
        }
        Expr::Index(x, idx) => {
            expr_ok(x)?;
            for i in idx {
                match &i.v {
                    Index::Expr(e) => expr_ok(e)?,
                    Index::Range(a, b) => {
                        if let Some(a) = a {
                            expr_ok(a)?;
                        }
                        if let Some(b) = b {
                            expr_ok(b)?;
                        }
                    }
                }
            }
        }
        Expr::Field(x, _) => expr_ok(x)?,
        Expr::VecLit(v) => {
            for e in v {
                expr_ok(e)?;
            }
        }
        Expr::MapLit(v) => {
            for (k, x) in v {
                expr_ok(k)?;
                expr_ok(x)?;
            }
        }
        Expr::StructLit(_, v) => {
            for (_, x) in v {
                expr_ok(x)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// count occurrences of one identifier in an expression — used by the
/// linear-ownership rule (no fanout of a state var in one update).
fn count_ident(e: &Sp<Expr>, name: &str, out: &mut usize) {
    match &e.v {
        Expr::Ident(n) => {
            if n == name {
                *out += 1;
            }
        }
        Expr::Unary(_, x) | Expr::Transpose(x) | Expr::Try(x) => count_ident(x, name, out),
        Expr::Bin(_, a, b) => {
            count_ident(a, name, out);
            count_ident(b, name, out);
        }
        Expr::Call(_, args, named) => {
            for a in args {
                count_ident(a, name, out);
            }
            for (_, a) in named {
                count_ident(a, name, out);
            }
        }
        Expr::Uncall(_, args) => {
            for a in args {
                count_ident(a, name, out);
            }
        }
        Expr::Index(x, idx) => {
            count_ident(x, name, out);
            for i in idx {
                match &i.v {
                    Index::Expr(e) => count_ident(e, name, out),
                    Index::Range(a, b) => {
                        if let Some(a) = a {
                            count_ident(a, name, out);
                        }
                        if let Some(b) = b {
                            count_ident(b, name, out);
                        }
                    }
                }
            }
        }
        Expr::Field(x, _) => count_ident(x, name, out),
        Expr::VecLit(v) => {
            for x in v {
                count_ident(x, name, out);
            }
        }
        Expr::MapLit(v) => {
            for (k, x) in v {
                count_ident(k, name, out);
                count_ident(x, name, out);
            }
        }
        Expr::StructLit(_, v) => {
            for (_, x) in v {
                count_ident(x, name, out);
            }
        }
        _ => {}
    }
}

/// every identifier occurring free in `e` — used for the Janus
/// no-self-reference rule on reversible updates.
fn free_vars(e: &Sp<Expr>, out: &mut HashSet<String>) {
    match &e.v {
        Expr::Ident(n) => {
            out.insert(n.clone());
        }
        Expr::Unary(_, x) | Expr::Transpose(x) | Expr::Try(x) => free_vars(x, out),
        Expr::Bin(_, a, b) => {
            free_vars(a, out);
            free_vars(b, out);
        }
        Expr::Call(_, args, named) => {
            for a in args {
                free_vars(a, out);
            }
            for (_, a) in named {
                free_vars(a, out);
            }
        }
        Expr::Index(x, idx) => {
            free_vars(x, out);
            for i in idx {
                match &i.v {
                    Index::Expr(e) => free_vars(e, out),
                    Index::Range(a, b) => {
                        if let Some(a) = a {
                            free_vars(a, out);
                        }
                        if let Some(b) = b {
                            free_vars(b, out);
                        }
                    }
                }
            }
        }
        Expr::Field(x, _) => free_vars(x, out),
        Expr::VecLit(v) => {
            for e in v {
                free_vars(e, out);
            }
        }
        Expr::MapLit(v) => {
            for (k, x) in v {
                free_vars(k, out);
                free_vars(x, out);
            }
        }
        Expr::StructLit(_, v) => {
            for (_, x) in v {
                free_vars(x, out);
            }
        }
        _ => {}
    }
}

// ================= `rev host fn` =================
//
// Host-stratum reversible functions on scalar or struct state.
// Scalar: `rev host fn f(state: T, ctx...) -> T` — one `var` seeded
// `var v = state`, tail `return v`.
// Struct: `rev host fn f(st: S, ctx...) -> S` — every field of S gets
// exactly one `var` seeded `var x = st.field`; the tail packs them
// back: `return S { field: var, ... }`. This is the multi-var state
// thread — ARX self-mixing (`x += rotl(y, r)`) is legal because the
// Janus rule is per-var: an update's RHS may read OTHER state vars,
// lets, and ctx, never itself and never `st`.
//
// Mutable vars seeded from ctx args stay banned: their final values
// are not returned, so the inverse could not recover their
// trajectories (the Bennett garbage problem). Host fns have side
// effects, so the only legal calls are the pure bitwise natives plus
// reversible composition with another `rev host fn`.
// `RevIf` recurses; its inverse swaps test/assertion roles while
// branches keep their correspondence (a-true means then ran).

/// what revck learned about a `rev host fn`'s state thread — shared
/// by the per-statement walker.
struct HRev {
    /// name of args[0] — the state arg (`st` / `out` in the inverse)
    state_arg: String,
    /// every mutable state var name
    vars: HashSet<String>,
    /// var name → state field it was seeded from ("" for scalar state)
    var_field: HashMap<String, String>,
    /// var name → host type of the state cell (scalar or nested struct)
    var_ty: HashMap<String, HTy>,
    /// scalar-state var name — `return <v>` tail
    scalar_var: Option<String>,
    /// struct-state name + decl-order field names — `return S{..}` tail
    struct_name: Option<String>,
    struct_fields: Vec<String>,
}

/// field names of a declared struct, in declaration order.
fn struct_fields(
    structs: &HashMap<String, Vec<(String, HTy)>>,
    name: &str,
) -> Option<Vec<String>> {
    structs.get(name).map(|fs| fs.iter().map(|(n, _)| n.clone()).collect())
}

fn check_hfn(
    f: &HFn,
    structs: &HashMap<String, Vec<(String, HTy)>>,
    hrev: &HashMap<&str, &HFn>,
) -> CResult<()> {
    if f.args.is_empty() {
        return diag(
            "`rev host fn` needs a state argument — `rev host fn f(state: T, ctx...) -> T`",
            0,
            0,
        );
    }
    let state_arg = f.args[0].0.v.clone();
    match &f.ret {
        Some(r) if r.v == f.args[0].1.v => {}
        _ => {
            let (l, c) = (f.args[0].0.line, f.args[0].0.col);
            return diag(
                "`rev host fn` must return the state type — the inverse maps output back to state",
                l,
                c,
            );
        }
    }

    // ---- state thread shape -------------------------------------
    let mut cx = HRev {
        state_arg: state_arg.clone(),
        vars: HashSet::new(),
        var_field: HashMap::new(),
        var_ty: HashMap::new(),
        scalar_var: None,
        struct_name: None,
        struct_fields: Vec::new(),
    };

    let is_struct = matches!(&f.args[0].1.v, HTy::Struct(_));
    if is_struct {
        let HTy::Struct(sname) = &f.args[0].1.v else {
            unreachable!()
        };
        let Some(fields) = struct_fields(structs, sname) else {
            let (l, c) = (f.args[0].0.line, f.args[0].0.col);
            return diag(
                format!("`rev host fn` state type `{sname}` is not a declared struct"),
                l,
                c,
            );
        };
        cx.struct_name = Some(sname.clone());
        cx.struct_fields = fields.clone();

        // every mutable top-level let must seed `var x = st.<field>`
        // for a distinct field; coverage must be total. A constant-
        // initialized mutable local is a bounded loop counter, not state.
        let mut used: HashMap<String, String> = HashMap::new(); // var -> field
        let mut field_vars: HashMap<String, String> = HashMap::new(); // field -> var
        let field_types: HashMap<String, HTy> = structs
            .get(sname)
            .map(|fs| fs.iter().cloned().collect())
            .unwrap_or_default();
        for s in &f.body {
            if let Stmt::Let {
                name,
                mutable: true,
                expr,
                ..
            } = &s.v
            {
                let field = match &expr.v {
                    Expr::Field(base, fname)
                        if matches!(&base.v, Expr::Ident(n) if *n == state_arg) =>
                    {
                        fname.v.clone()
                    }
                    _ => {
                        if const_int(expr).is_some() {
                            continue; // bounded loop counter
                        }
                        return diag(
                            format!(
                                "state vars on struct state must init as `var {} = {state_arg}.<field>` or a constant loop counter",
                                name.v
                            ),
                            expr.line,
                            expr.col,
                        );
                    }
                };
                if !fields.contains(&field) {
                    return diag(
                        format!("`{state_arg}` has no field `{field}`"),
                        expr.line,
                        expr.col,
                    );
                }
                if used.contains_key(&name.v) || field_vars.contains_key(&field) {
                    return diag(
                        "each state field gets exactly one `var` — no sharing, no rebinding",
                        name.line,
                        name.col,
                    );
                }
                used.insert(name.v.clone(), field.clone());
                field_vars.insert(field.clone(), name.v.clone());
                cx.vars.insert(name.v.clone());
                cx.var_field.insert(name.v.clone(), field.clone());
                if let Some(ty) = field_types.get(&field) {
                    cx.var_ty.insert(name.v.clone(), ty.clone());
                }
            }
        }
        if cx.vars.len() != fields.len() {
            let (l, c) = (f.args[0].0.line, f.args[0].0.col);
            return diag(
                format!(
                    "struct state needs one `var` per field — `{sname}` has {} fields, found {}",
                    fields.len(),
                    cx.vars.len()
                ),
                l,
                c,
            );
        }
    } else {
        // scalar state — exactly one var seeded `var v = state`; a
        // constant-initialized mutable local is a bounded loop counter.
        let mut var_name: Option<String> = None;
        for s in &f.body {
            if let Stmt::Let {
                name,
                mutable,
                expr,
                ..
            } = &s.v
            {
                if *mutable {
                    if matches!(&expr.v, Expr::Ident(n) if *n == state_arg) {
                        if var_name.is_some() {
                            return diag(
                                "scalar `rev host fn` supports a single state thread — one `var` (use a struct for multi-var state)",
                                s.line,
                                s.col,
                            );
                        }
                        var_name = Some(name.v.clone());
                    } else if const_int(expr).is_some() {
                        // bounded loop counter
                    } else {
                        return diag(
                            format!(
                                "state var must init as `var {} = {state_arg}` or a constant loop counter",
                                name.v
                            ),
                            expr.line,
                            expr.col,
                        );
                    }
                }
            }
        }
        let Some(vname) = var_name else {
            let (l, c) = (f.args[0].0.line, f.args[0].0.col);
            return diag(
                "`rev host fn` needs a mutable state thread — declare `var v = <state arg>`",
                l,
                c,
            );
        };
        cx.scalar_var = Some(vname.clone());
        cx.vars.insert(vname.clone());
        cx.var_ty.insert(vname.clone(), f.args[0].1.v.clone());
        cx.var_field.insert(vname, String::new());
    }

    // loop counters: top-level mutable lets with constant initializers
    // that are not state seeds. They are local scratch, not returned.
    let mut counters: HashSet<String> = HashSet::new();
    let mut counter_vals: HashMap<String, i64> = HashMap::new();
    let mut counter_names: HashSet<String> = HashSet::new();
    for s in &f.body {
        if let Stmt::Let {
            name,
            mutable: true,
            expr,
            ..
        } = &s.v
        {
            if !cx.vars.contains(&name.v) {
                if let Some(v) = const_int(expr) {
                    if !counter_names.insert(name.v.clone()) {
                        return diag(
                            format!("loop counter `{}` declared twice", name.v),
                            name.line,
                            name.col,
                        );
                    }
                    counters.insert(name.v.clone());
                    counter_vals.insert(name.v.clone(), v);
                }
            }
        }
    }

    let mut env: HashMap<String, Bind> = HashMap::new();
    for (n, _) in &f.args {
        env.insert(n.v.clone(), Bind::Param);
    }
    let n = f.body.len();
    for (i, s) in f.body.iter().enumerate() {
        hstmt(
            s,
            &mut env,
            i + 1 == n,
            false,
            &cx,
            hrev,
            &counters,
            &mut counter_vals,
        )?;
    }
    Ok(())
}

/// host-stratum reversible statement — `RevIf` recurses with
/// branch-local env scoping, the tail return must pack the state,
/// and every expression must be call-free (pure bitwise natives
/// excepted — see `host_expr_ok`).
fn hstmt(
    s: &Sp<Stmt>,
    env: &mut HashMap<String, Bind>,
    is_last: bool,
    in_branch: bool,
    cx: &HRev,
    hrev: &HashMap<&str, &HFn>,
    counters: &HashSet<String>,
    counter_vals: &mut HashMap<String, i64>,
) -> CResult<()> {
    match &s.v {
        Stmt::Let {
            name, mutable, expr, ..
        } => {
            if env.contains_key(&name.v) {
                return diag(
                    format!("`{}` is already bound — reversible code never rebinds", name.v),
                    name.line,
                    name.col,
                );
            }
            host_expr_ok(expr)?;
            if *mutable {
                if in_branch {
                    return diag(
                        "state `var`s are declared at the fn top level — branch vars can't be recovered by the inverse",
                        name.line,
                        name.col,
                    );
                }
                if !cx.vars.contains(&name.v) && !counters.contains(&name.v) {
                    return diag(
                        format!(
                            "mutable local `{}` is not a state seed or a constant loop counter",
                            name.v
                        ),
                        name.line,
                        name.col,
                    );
                }
                // top-level mutable lets are state seeds or counters —
                // validated by check_hfn's pre-scan.
            } else {
                let mut fv = HashSet::new();
                free_vars(expr, &mut fv);
                if fv.contains(&cx.state_arg) || fv.iter().any(|v| cx.vars.contains(v)) {
                    return diag(
                        "`let` in `rev host fn` may not capture the state arg or any state var",
                        name.line,
                        name.col,
                    );
                }
            }
            let bind = if *mutable {
                if cx.vars.contains(&name.v) {
                    Bind::Var
                } else {
                    Bind::Counter
                }
            } else {
                Bind::Let
            };
            env.insert(name.v.clone(), bind);
            Ok(())
        }
        Stmt::Assign { name, op, expr } => {
            match env.get(&name.v) {
                Some(Bind::Counter) => {
                    if !matches!(op, AssignOp::Add | AssignOp::Sub)
                        || const_int(expr).is_none()
                    {
                        return diag(
                            format!(
                                "loop counter `{}` only supports a literal `+= k` / `-= k` step",
                                name.v
                            ),
                            name.line,
                            name.col,
                        );
                    }
                    return Ok(());
                }
                Some(Bind::Var) => {}
                Some(_) => {
                    return diag(
                        format!("`{}` is not mutable — reversible updates need a `var`", name.v),
                        name.line,
                        name.col,
                    )
                }
                None => {
                    return diag(format!("`{}` is unbound", name.v), name.line, name.col)
                }
            }
            if !cx.vars.contains(&name.v) {
                return diag(
                    "updates may only target state vars — ctx-seeded `var`s can't be recovered",
                    name.line,
                    name.col,
                );
            }
            if !rev_op(*op) {
                if *op == AssignOp::Set {
                    // `x = g(x, ctx)` / `x = uncall g(x, ctx)` —
                    // reversible composition. The callee is a
                    // `rev host fn`, so its inverse is compiler-derived
                    // and the assignment is bijective in `x` for fixed
                    // ctx (which may only read other time-slices).
                    return check_compose(name, expr, cx, hrev, s.line, s.col);
                }
                return diag(
                    format!("`{}{}` is not a reversible update — +=, -=, ^= only", name.v, op_text(*op)),
                    name.line,
                    name.col,
                );
            }
            let mut fv = HashSet::new();
            free_vars(expr, &mut fv);
            // Linear ownership: a state var may not be duplicated inside
            // one update expression (fanout violates the no-cloning rule).
            for sv in &cx.vars {
                let mut uses = 0usize;
                count_ident(expr, sv, &mut uses);
                if uses > 1 {
                    return diag(
                        format!(
                            "linear ownership: state var `{sv}` appears {uses} times in one update — fanout is not reversible"
                        ),
                        expr.line,
                        expr.col,
                    );
                }
            }
            if fv.contains(&cx.state_arg) {
                return diag(
                    "update RHS may not read the state arg — in the inverse it is the output",
                    name.line,
                    name.col,
                );
            }
            // Janus rule, per-var: the LHS must not occur in its own
            // RHS — other state vars are fine (Bennett ordering
            // restores their time-slices).
            if fv.contains(&name.v) {
                return diag(
                    format!("`{}` appears in its own update — the RHS must not depend on the LHS", name.v),
                    name.line,
                    name.col,
                );
            }
            host_expr_ok(expr)?;
            Ok(())
        }
        Stmt::RevIf {
            test,
            assertion,
            then,
            els,
        } => {
            host_expr_ok(test)?;
            host_expr_ok(assertion)?;
            // predicates may read state vars (time-slices match across
            // the inverse) but never the state arg itself.
            for e in [test, assertion] {
                let mut fv = HashSet::new();
                free_vars(e, &mut fv);
                if fv.contains(&cx.state_arg) {
                    return diag(
                        "`fi` predicates may not read the state arg — in the inverse it is the output",
                        e.line,
                        e.col,
                    );
                }
            }
            if els.is_empty() {
                return diag("`fi` needs an `else` branch — reversible conditionals are dual", s.line, s.col);
            }
            // branch-local bindings don't leak — clone the env per side
            let mut tenv = env.clone();
            let mut tcv = counter_vals.clone();
            for st in then {
                hstmt(st, &mut tenv, false, true, cx, hrev, counters, &mut tcv)?;
            }
            let mut eenv = env.clone();
            let mut ecv = counter_vals.clone();
            for st in els {
                hstmt(st, &mut eenv, false, true, cx, hrev, counters, &mut ecv)?;
            }
            Ok(())
        }
        Stmt::For { var, lo, hi, body } => {
            let (lo_n, hi_n) = match (&lo.v, &hi.v) {
                (Expr::Int(a), Expr::Int(b)) => (*a, *b),
                _ => {
                    return diag(
                        "`for` in `rev host fn` needs constant literal bounds — data-dependent loops cannot be all-input proved (bounded termination is required)",
                        s.line,
                        s.col,
                    )
                }
            };
            if hi_n < lo_n {
                return diag("`for` bounds are empty or reversed (hi < lo)", s.line, s.col);
            }
            if hi_n - lo_n > MAX_REV_LOOP_TRIPS {
                return diag(
                    format!("`for` trip count exceeds the bounded fragment limit ({MAX_REV_LOOP_TRIPS})"),
                    s.line,
                    s.col,
                );
            }
            if env.contains_key(&var.v) || cx.vars.contains(&var.v) || cx.state_arg == var.v {
                return diag(
                    format!("loop variable `{}` shadows an existing binding", var.v),
                    var.line,
                    var.col,
                );
            }
            let mut benv = env.clone();
            benv.insert(var.v.clone(), Bind::Let);
            for st in body {
                hstmt(st, &mut benv, false, true, cx, hrev, counters, counter_vals)?;
            }
            Ok(())
        }
        Stmt::While { cond, body } => {
            host_expr_ok(cond)?;
            let Some((counter, cmp, bound)) = loop_condition(cond) else {
                return diag(
                    "`while` in `rev host fn` needs a bounded counter condition `i < constant`",
                    s.line,
                    s.col,
                );
            };
            if env.get(&counter) != Some(&Bind::Counter) {
                return diag(
                    format!("`while` counter `{counter}` must be a `var` declared with a constant initializer"),
                    cond.line,
                    cond.col,
                );
            }
            let Some(&init) = counter_vals.get(&counter) else {
                return diag(
                    format!("`while` counter `{counter}` has no constant initializer"),
                    cond.line,
                    cond.col,
                );
            };
            let (step, _) = loop_counter_step(body, &counter).map_err(|e| Diag {
                msg: e,
                line: s.line,
                col: s.col,
            })?;
            let (_, final_v) = loop_trips(cmp, init, bound, step).map_err(|e| Diag {
                msg: e,
                line: s.line,
                col: s.col,
            })?;
            // validate the state body (the counter update is replayed by the
            // inverse from the statically known trip count).
            let mut benv = env.clone();
            let mut bcv = counter_vals.clone();
            if !body.is_empty() {
                for st in &body[..body.len() - 1] {
                    hstmt(st, &mut benv, false, true, cx, hrev, counters, &mut bcv)?;
                }
            }
            counter_vals.insert(counter, final_v);
            Ok(())
        }
        Stmt::Match { expr, arms } => {
            host_expr_ok(expr)?;
            let mut fv = HashSet::new();
            free_vars(expr, &mut fv);
            let touches_state = fv.contains(&cx.state_arg)
                || cx.vars.iter().any(|n| fv.contains(n));
            if touches_state {
                return diag(
                    "`match` in `rev host fn` must dispatch on context, not a mutable state var",
                    s.line,
                    s.col,
                );
            }
            if arms.is_empty()
                || !arms.iter().any(|(p, _)| matches!(p, Pat::Wildcard(..)))
            {
                return diag(
                    "`match` in `rev host fn` needs a wildcard arm so the inverse is total",
                    s.line,
                    s.col,
                );
            }
            for (_, body) in arms {
                let mut aenv = env.clone();
                let mut acv = counter_vals.clone();
                for st in body {
                    hstmt(st, &mut aenv, false, true, cx, hrev, counters, &mut acv)?;
                }
            }
            Ok(())
        }
        Stmt::Return(e) => {
            if !is_last {
                return diag("`return` in `rev host fn` must be the last statement", s.line, s.col);
            }
            match e {
                Some(e) => match (&e.v, &cx.scalar_var, &cx.struct_name) {
                    (Expr::Ident(n), Some(v), None) if n == v => Ok(()),
                    (Expr::StructLit(sn, fields), None, Some(sname))
                        if sn.v == *sname =>
                    {
                        // every decl field present once, bound to the
                        // var seeded from it
                        let mut seen: HashSet<&str> = HashSet::new();
                        for (fname, fe) in fields {
                            let fv = &fname.v;
                            if !cx.struct_fields.iter().any(|f| f == fv) {
                                return diag(
                                    format!("`{sname}` has no field `{fv}`"),
                                    fname.line,
                                    fname.col,
                                );
                            }
                            if !seen.insert(fv.as_str()) {
                                return diag(
                                    format!("field `{fv}` returned twice"),
                                    fname.line,
                                    fname.col,
                                );
                            }
                            match &fe.v {
                                Expr::Ident(v)
                                    if cx.var_field.get(v).map(|s| s.as_str())
                                        == Some(fv.as_str()) => {}
                                _ => {
                                    return diag(
                                        format!("return field `{fv}` must be the state var seeded from `{fv}`"),
                                        fe.line,
                                        fe.col,
                                    )
                                }
                            }
                        }
                        if seen.len() != cx.struct_fields.len() {
                            return diag(
                                format!("`return {sname}` must pack every state field"),
                                e.line,
                                e.col,
                            );
                        }
                        Ok(())
                    }
                    (Expr::Ident(_), None, Some(sname)) => diag(
                        format!("struct-state `rev host fn` must end `return {sname}` packing all fields"),
                        e.line,
                        e.col,
                    ),
                    _ => {
                        let want = cx
                            .scalar_var
                            .clone()
                            .unwrap_or_else(|| "<state struct>".to_string());
                        diag(
                            format!("`rev host fn` must end `return {want}` — the recovered state"),
                            s.line,
                            s.col,
                        )
                    }
                },
                None => diag(
                    "`rev host fn` needs a `return` — the recovered state",
                    s.line,
                    s.col,
                ),
            }
        }
        Stmt::Expr(e) => {
            if is_last {
                let want = cx
                    .scalar_var
                    .clone()
                    .unwrap_or_else(|| "<state struct>".to_string());
                return diag(
                    format!("`rev host fn` must end `return {want}`"),
                    s.line,
                    s.col,
                );
            }
            host_expr_ok(e)
        }
        Stmt::Swap { left, right } => {
            // `<=>` between two state vars is self-inverse and legal —
            // it's how ARX rotations land: decompose `ror(x,r)` into a
            // zero-seeded workspace var (`t ^= shr(x,r); t ^= shl(x,64-r)`
            // — disjoint bit fields, so xor == or), then `x <=> t`.
            let lname = match &left.v {
                Expr::Ident(n) => n.as_str(),
                _ => {
                    return diag(
                        "`<=>` operands must be plain state var names",
                        left.line,
                        left.col,
                    )
                }
            };
            let rname = match &right.v {
                Expr::Ident(n) => n.as_str(),
                _ => {
                    return diag(
                        "`<=>` operands must be plain state var names",
                        right.line,
                        right.col,
                    )
                }
            };
            if !cx.vars.contains(lname) || !cx.vars.contains(rname) {
                return diag(
                    "`<=>` may only exchange state vars",
                    s.line,
                    s.col,
                );
            }
            host_expr_ok(left)?;
            host_expr_ok(right)?;
            Ok(())
        }
        Stmt::Uncall { name: callee, .. } => diag(
            format!(
                "`uncall {}` must bind the recovered state — use `<state> = uncall {}(<state>, ...)`",
                callee.v, callee.v
            ),
            s.line,
            s.col,
        ),
        _ => diag(
            "irreversible statement form — `rev host fn` allows let/var updates, reversible calls, `fi`, bounded loops, context-dispatched `match`, and a final `return`",
            s.line,
            s.col,
        ),
    }
}

/// `x = g(x, ctx)` / `x = uncall g(x, ctx)` — composition of one
/// scalar state thread with another `rev host fn`.
///
/// The callee must have a single `i64` state thread, and the first
/// argument must be the assignment target itself, so the call updates
/// that thread in place (this is exactly what the gate pass inlines).
/// Context args are pure and may read other state vars — their
/// time-slices are restored by the inverse — but never the target or
/// the state argument.
fn check_compose(
    name: &Sp<String>,
    expr: &Sp<Expr>,
    cx: &HRev,
    hrev: &HashMap<&str, &HFn>,
    l: usize,
    c: usize,
) -> CResult<()> {
    let (callee_name, args) = match &expr.v {
        Expr::Call(g, args, named) if named.is_empty() => (g.as_str(), args),
        Expr::Uncall(g, args) => (g.as_str(), args),
        _ => {
            return diag(
                format!(
                    "`{} = ...` in a `rev host fn` is only reversible composition — use `{} = g({}, ...)` or `{} = uncall g({}, ...)`",
                    name.v, name.v, name.v, name.v, name.v
                ),
                l,
                c,
            )
        }
    };
    let Some(g) = hrev.get(callee_name) else {
        return diag(
            format!(
                "`{callee_name}` is not a `rev host fn` — composition needs a reversible callee"
            ),
            l,
            c,
        );
    };
    // Composition supports both scalar-state and struct-state callees.
    // The target state cell must have exactly the callee's state type;
    // for struct state that means the declaration order, field names and
    // field types must agree, so the forward and inverse field packing
    // match. Struct-state callees can be composed when the target cell is
    // a state var of the same struct type (including a nested struct field
    // of a larger struct-state function).
    let callee_state_ty = &g.args[0].1.v;
    let target_ty = cx.var_ty.get(&name.v).cloned();
    let types_match = match (target_ty.as_ref(), callee_state_ty) {
        (Some(a), b) if a.is_int_scalar() => {
            a.int_bits() == b.int_bits() && b.int_bits().is_some()
        }
        (Some(HTy::Struct(a)), HTy::Struct(b)) => a == b,
        _ => false,
    };
    if !types_match {
        return diag(
            format!(
                "composition target `{}` type is incompatible with `{callee_name}` state type {:?}",
                name.v, callee_state_ty
            ),
            l,
            c,
        );
    }
    match &g.ret {
        Some(r) if r.v == g.args[0].1.v => {}
        _ => {
            return diag(
                format!(
                    "`{callee_name}` must return its state type to be composed"
                ),
                l,
                c,
            )
        }
    }
    if args.len() != g.args.len() {
        return diag(
            format!(
                "`{callee_name}` expects {} args, found {}",
                g.args.len(),
                args.len()
            ),
            l,
            c,
        );
    }
    let first = &args[0];
    match &first.v {
        Expr::Ident(n) if *n == name.v => {}
        _ => {
            return diag(
                format!(
                    "the first argument to `{callee_name}` must be `{}` itself — the call updates that state thread in place",
                    name.v
                ),
                first.line,
                first.col,
            )
        }
    }
    for a in &args[1..] {
        host_expr_ok(a)?;
        let mut fv = HashSet::new();
        free_vars(a, &mut fv);
        if fv.contains(&cx.state_arg) {
            return diag(
                "composition args may not read the state arg — in the inverse it is the output",
                a.line,
                a.col,
            );
        }
        if fv.contains(&name.v) {
            return diag(
                format!(
                    "composition args may not read `{}` — it is the thread being overwritten",
                    name.v
                ),
                a.line,
                a.col,
            );
        }
    }
    Ok(())
}

/// host rev expressions must be pure — the only calls allowed are
/// the pure-native bitwise set (`bitand`/`bitor`/`bitxor`/`shl`/
/// `shr`/`rotl`/`ror`), the ARX primitive surface. Every other call
/// stays banned: host fns can print, witness, and mutate state.
fn host_expr_ok(e: &Sp<Expr>) -> CResult<()> {
    match &e.v {
        Expr::Call(name, pos, named) => {
            if named.is_empty()
                && crate::hostck::PURE_NATIVE_NAMES.contains(&name.as_str())
            {
                for a in pos {
                    host_expr_ok(a)?;
                }
                return Ok(());
            }
            diag(
                "calls are not pure on the host stratum — `rev host fn`s allow only pure bitwise natives",
                e.line,
                e.col,
            )
        }
        Expr::Uncall(..) => diag(
            "calls are not pure on the host stratum — `rev host fn`s are self-contained",
            e.line,
            e.col,
        ),
        Expr::Try(_) => diag("`?` is control flow — not reversible", e.line, e.col),
        _ => expr_ok(e),
    }
}
