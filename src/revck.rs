//! revck — the reversibility checker.
//!
//! `rev fn` bodies are validated here before typeck lowers them: every
//! state update must be bijective, control flow must be dual-branch,
//! and `uncall`/`inv` targets must themselves be reversible. Same shape
//! as `hostck` — a checker that makes irreversible programs
//! unrepresentable. Spec: `coyote-apple/REV_SPEC.md`.

use std::collections::{HashMap, HashSet};

use crate::ast::{
    AssignOp, BinOp, Decl, DType, Expr, Fn, HFn, HTy, Index, Program, Sp, Stmt, Target, UnOp,
};
use crate::{diag, CResult};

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
}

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
    // struct table: name → field names in decl order — `rev host fn`
    // struct-state checks need it for the var↔field bijection.
    let structs: HashMap<String, Vec<String>> = p
        .decls
        .iter()
        .filter_map(|d| match d {
            Decl::Struct { name, fields, .. } => Some((
                name.v.clone(),
                fields.iter().map(|(n, _)| n.v.clone()).collect(),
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

fn const_int(e: &Sp<Expr>) -> Option<i64> {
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
    // exactly one var, seeded by identity from the state arg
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
                if var_name.is_some() {
                    return diag(
                        "`rev fn` v1 supports a single state thread — one `var`",
                        s.line,
                        s.col,
                    );
                }
                if !matches!(&expr.v, Expr::Ident(n) if *n == state_arg) {
                    return diag(
                        format!(
                            "state var must init as `var {} = {state_arg}` — the inverse re-seeds from the output",
                            name.v
                        ),
                        expr.line,
                        expr.col,
                    );
                }
                var_name = Some(name.v.clone());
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
            Stmt::Assign { name, expr, .. } => {
                if name.v != vname {
                    return diag(
                        format!(
                            "`rev fn` v1: updates must target `{vname}` — the single state thread"
                        ),
                        name.line,
                        name.col,
                    );
                }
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
    for s in &f.body {
        stmt(s, &mut env, fns)?;
    }
    Ok(())
}

fn stmt(
    s: &Sp<Stmt>,
    env: &mut HashMap<String, Bind>,
    fns: &HashMap<&str, (Target, usize)>,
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
            env.insert(
                name.v.clone(),
                if *mutable { Bind::Var } else { Bind::Let },
            );
            Ok(())
        }
        Stmt::Assign { name, op, expr } => {
            match env.get(&name.v) {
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
                stmt(st, &mut tenv, fns)?;
            }
            let mut eenv = env.clone();
            for st in els {
                stmt(st, &mut eenv, fns)?;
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
        Stmt::Match { .. } => diag(
            "`match` is not reversible — encode the dispatch with `if .. fi`",
            s.line,
            s.col,
        ),
        Stmt::While { .. } | Stmt::For { .. } => diag(
            "loops are not yet reversible in `rev fn` — the `from..do..loop..until` form lands with host-stratum rev support",
            s.line,
            s.col,
        ),
        Stmt::Break | Stmt::Continue => diag(
            "`break`/`continue` are unreachable in `rev fn`",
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
    /// scalar-state var name — `return <v>` tail
    scalar_var: Option<String>,
    /// struct-state name + decl-order field names — `return S{..}` tail
    struct_name: Option<String>,
    struct_fields: Vec<String>,
}

/// field names of a declared struct, in declaration order.
fn struct_fields(
    structs: &HashMap<String, Vec<String>>,
    name: &str,
) -> Option<Vec<String>> {
    structs.get(name).cloned()
}

fn check_hfn(
    f: &HFn,
    structs: &HashMap<String, Vec<String>>,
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
        // for a distinct field; coverage must be total.
        let mut used: HashMap<String, String> = HashMap::new(); // var -> field
        let mut field_vars: HashMap<String, String> = HashMap::new(); // field -> var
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
                        return diag(
                            format!(
                                "state vars on struct state must init as `var {} = {state_arg}.<field>`",
                                name.v
                            ),
                            expr.line,
                            expr.col,
                        )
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
                cx.var_field.insert(name.v.clone(), field);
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
        // scalar state — exactly one var seeded `var v = state`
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
                    if var_name.is_some() {
                        return diag(
                            "scalar `rev host fn` supports a single state thread — one `var` (use a struct for multi-var state)",
                            s.line,
                            s.col,
                        );
                    }
                    if !matches!(&expr.v, Expr::Ident(n) if *n == state_arg) {
                        return diag(
                            format!(
                                "state var must init as `var {} = {state_arg}` — the inverse re-seeds from the output",
                                name.v
                            ),
                            expr.line,
                            expr.col,
                        );
                    }
                    var_name = Some(name.v.clone());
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
        cx.var_field.insert(vname, String::new());
    }

    let mut env: HashMap<String, Bind> = HashMap::new();
    for (n, _) in &f.args {
        env.insert(n.v.clone(), Bind::Param);
    }
    let n = f.body.len();
    for (i, s) in f.body.iter().enumerate() {
        hstmt(s, &mut env, i + 1 == n, false, &cx, hrev)?;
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
                // top-level mutable lets are the state seeds — validated
                // by check_hfn's pre-scan.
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
            env.insert(
                name.v.clone(),
                if *mutable { Bind::Var } else { Bind::Let },
            );
            Ok(())
        }
        Stmt::Assign { name, op, expr } => {
            match env.get(&name.v) {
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
            for st in then {
                hstmt(st, &mut tenv, false, true, cx, hrev)?;
            }
            let mut eenv = env.clone();
            for st in els {
                hstmt(st, &mut eenv, false, true, cx, hrev)?;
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
            if hi_n - lo_n > 4096 {
                return diag(
                    "`for` trip count exceeds the bounded fragment limit (4096)",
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
                hstmt(st, &mut benv, false, true, cx, hrev)?;
            }
            Ok(())
        }
        Stmt::While { .. } => diag(
            "`while` is unbounded — `prove` requires bounded termination; use a constant-trip `for` loop in `rev host fn`",
            s.line,
            s.col,
        ),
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
            "irreversible statement form — `rev host fn` allows let/var updates, reversible calls, `fi`, and a final `return`",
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
    if !g.args[0].1.v.is_int_scalar() {
        return diag(
            format!(
                "composition needs a fixed-width integer scalar state callee — `{callee_name}` has a struct state thread"
            ),
            l,
            c,
        );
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
