//! rev_lower — derive the compiler-generated inverse of a `rev fn`.
//!
//! Runs after `revck` has proven the v1 signature discipline:
//! `rev fn f(state: T, ctx...) -> T` with a single `var v = state`
//! thread, pure lets, bijective updates, and `v` as the tail. The
//! derived inverse swaps the signature — it takes the forward output
//! plus the ctx args and returns the recovered state:
//!
//! ```text
//! rev fn f(s: T, k: K) -> T { var v = s; v += e1; v ^= e2; v }
//!   ⇒
//! rev fn f_inv(out: T, k: K) -> T {
//!     var v = out;   // re-seed from the output
//!     <pure lets, forward order — they are time-invariant>
//!     v ^= e2;       // Xor is self-inverse
//!     v -= e1;       // Add inverts to Sub
//!     v              // tail = recovered state
//! }
//! ```
//!
//! Correctness argument (Bennett ordering): every update RHS reads
//! only params, ctx args, and lets — revck bans state-arg and var
//! captures — so each RHS evaluates identically in forward and
//! inverse passes. Reversing statement order and inverting each op
//! therefore walks the trajectory backward exactly.
//!
//! A `rev fn` with an `inv name` clause is skipped: that inverse is
//! hand-written and oracle-verified instead of derived.

use crate::ast::{sp, AssignOp, Expr, Fn, HFn, Sp, Stmt, Target, UnOp};

/// invert a compound-assign op — Add↔Sub, Xor is self-inverse.
/// Set/Mul/Div never reach here (revck rejects them).
fn inv_op(op: AssignOp) -> AssignOp {
    match op {
        AssignOp::Add => AssignOp::Sub,
        AssignOp::Sub => AssignOp::Add,
        AssignOp::Xor => AssignOp::Xor,
        other => other,
    }
}

/// derive the inverse `Fn` for a rev fn that passed revck.
/// Returns `None` when the fn declared `inv name` (hand-written
/// inverse) or doesn't match the derivable v1 shape.
pub fn inverse_fn(f: &Fn) -> Option<Fn> {
    if f.inv.is_some() || f.args.is_empty() {
        return None;
    }
    let ret = f.ret.clone()?;
    let (l, c) = f
        .args
        .first()
        .map(|(n, _)| (n.line, n.col))
        .unwrap_or((0, 0));

    // inverse signature: `out` carries the forward return type, then
    // the ctx args verbatim; return type is the state arg's type.
    let mut args = Vec::with_capacity(f.args.len());
    args.push((sp("out".to_string(), l, c), ret.clone()));
    args.extend(f.args[1..].iter().cloned());

    // find the state var name — revck guarantees exactly one `var`
    // seeded from args[0]; fall back gracefully if absent.
    let state_arg = f.args[0].0.v.clone();
    let vname = f
        .body
        .iter()
        .find_map(|s| match &s.v {
            Stmt::Let {
                name,
                mutable: true,
                expr,
                ..
            } if matches!(&expr.v, Expr::Ident(n) if *n == state_arg) => Some(name.v.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "__rev_state".to_string());

    let mut body: Vec<Sp<Stmt>> = Vec::with_capacity(f.body.len() + 2);

    // 1. re-seed the state var from `out`
    body.push(sp(
        Stmt::Let {
            name: sp(vname.clone(), l, c),
            hty: None,
            ty: None,
            mutable: true,
            expr: sp(Expr::Ident("out".to_string()), l, c),
        },
        l,
        c,
    ));

    // 2. pure lets in forward order — revck restricts them to
    //    params/ctx/other lets, so they are time-invariant and their
    //    let→let dependencies stay satisfied.
    for s in &f.body {
        if let Stmt::Let {
            mutable: false, ..
        } = s.v
        {
            body.push(s.clone());
        }
    }

    // 3. updates in reverse order with inverted ops, bounded loops, match
    inv_tensor_body(&f.body, &mut body);

    // 4. tail: the recovered state
    body.push(sp(Stmt::Expr(sp(Expr::Ident(vname), l, c)), l, c));

    let inv_name = f
        .inv
        .as_ref()
        .map(|i| i.v.clone())
        .unwrap_or_else(|| format!("{}_inv", f.name));

    Some(Fn {
        name: inv_name,
        target: Target::Rev,
        site: f.site,
        dims: f.dims.clone(),
        args,
        ret: Some(f.args[0].1.clone()),
        inv: None,
        body,
    })
}

/// collect every derivable inverse for a program's rev fns — tensor
/// `rev fn`s and `rev host fn`s alike.
pub fn inverses(p: &crate::ast::Program) -> Vec<crate::ast::Decl> {
    let structs: std::collections::HashMap<String, Vec<String>> = p
        .decls
        .iter()
        .filter_map(|d| match d {
            crate::ast::Decl::Struct { name, fields, .. } => Some((
                name.v.clone(),
                fields.iter().map(|(n, _)| n.v.clone()).collect(),
            )),
            _ => None,
        })
        .collect();
    p.decls
        .iter()
        .filter_map(|d| match d {
            crate::ast::Decl::Fn(f) if f.v.target == Target::Rev => {
                inverse_fn(&f.v).map(|inv| {
                    crate::ast::Decl::Fn(sp(inv, f.line, f.col))
                })
            }
            crate::ast::Decl::HostFn(f) if f.v.rev => {
                inverse_hfn(&f.v, &structs).map(|inv| {
                    crate::ast::Decl::HostFn(sp(inv, f.line, f.col))
                })
            }
            _ => None,
        })
        .collect()
}

// ================= `rev host fn` inverses =================
//
// Same discipline as tensor inverses, on host types: the inverse
// takes the forward output plus ctx args and returns the recovered
// state. Struct state unpacks field-by-field (`var x = out.field`);
// the tail repacks `S { field: var, ... }`. `RevIf` inverts
// Janus-style — assertion becomes the entry test, test becomes the
// exit assertion, branches keep their correspondence with inverted
// contents. Host rev fns have no `inv` clause in v1 — the inverse
// is always derived as `{name}_inv`.

use crate::ast::HTy;

/// invert a block of host statements (Bennett order — reverse
/// iteration). Pure `let`s are time-invariant under revck rules, so
/// they are re-emitted at the top of the inverted block: updates
/// inside the block may reference them, and branch scope is
/// preserved.
fn inv_hblock(stmts: &[Sp<Stmt>], out: &mut Vec<Sp<Stmt>>) {
    for s in stmts {
        if let Stmt::Let {
            mutable: false, ..
        } = s.v
        {
            out.push(s.clone());
        }
    }
    for s in stmts.iter().rev() {
        inv_hstmt(s, out);
    }
}

fn subst_expr(e: &Sp<Expr>, var: &str, val: i64) -> Sp<Expr> {
    let r = match &e.v {
        Expr::Ident(n) if n == var => Expr::Int(val),
        Expr::Unary(op, a) => Expr::Unary(*op, Box::new(subst_expr(a, var, val))),
        Expr::Bin(op, a, b) => Expr::Bin(
            *op,
            Box::new(subst_expr(a, var, val)),
            Box::new(subst_expr(b, var, val)),
        ),
        Expr::Call(n, args, named) => Expr::Call(
            n.clone(),
            args.iter().map(|a| subst_expr(a, var, val)).collect(),
            named.iter().map(|(k, a)| (k.clone(), subst_expr(a, var, val))).collect(),
        ),
        Expr::Uncall(n, args) => Expr::Uncall(
            n.clone(),
            args.iter().map(|a| subst_expr(a, var, val)).collect(),
        ),
        Expr::Field(base, f) => Expr::Field(Box::new(subst_expr(base, var, val)), f.clone()),
        Expr::Try(a) => Expr::Try(Box::new(subst_expr(a, var, val))),
        Expr::StructLit(n, fs) => Expr::StructLit(
            n.clone(),
            fs.iter().map(|(k, x)| (k.clone(), subst_expr(x, var, val))).collect(),
        ),
        Expr::VecLit(xs) => Expr::VecLit(xs.iter().map(|x| subst_expr(x, var, val)).collect()),
        Expr::MapLit(xs) => Expr::MapLit(
            xs.iter()
                .map(|(k, v)| (subst_expr(k, var, val), subst_expr(v, var, val)))
                .collect(),
        ),
        other => other.clone(),
    };
    sp(r, e.line, e.col)
}

fn subst_stmt(st: &Sp<Stmt>, var: &str, val: i64) -> Sp<Stmt> {
    let r = match &st.v {
        Stmt::Let { name, hty, ty, mutable, expr } => Stmt::Let {
            name: name.clone(),
            hty: hty.clone(),
            ty: ty.clone(),
            mutable: *mutable,
            expr: subst_expr(expr, var, val),
        },
        Stmt::Assign { name, op, expr } => Stmt::Assign {
            name: name.clone(),
            op: *op,
            expr: subst_expr(expr, var, val),
        },
        Stmt::Store { target, op, expr } => Stmt::Store {
            target: subst_expr(target, var, val),
            op: *op,
            expr: subst_expr(expr, var, val),
        },
        Stmt::If { cond, then, els } => Stmt::If {
            cond: subst_expr(cond, var, val),
            then: then.iter().map(|x| subst_stmt(x, var, val)).collect(),
            els: els.iter().map(|x| subst_stmt(x, var, val)).collect(),
        },
        Stmt::RevIf { test, assertion, then, els } => Stmt::RevIf {
            test: subst_expr(test, var, val),
            assertion: subst_expr(assertion, var, val),
            then: then.iter().map(|x| subst_stmt(x, var, val)).collect(),
            els: els.iter().map(|x| subst_stmt(x, var, val)).collect(),
        },
        Stmt::Swap { left, right } => Stmt::Swap {
            left: subst_expr(left, var, val),
            right: subst_expr(right, var, val),
        },
        Stmt::Uncall { name, args } => Stmt::Uncall {
            name: name.clone(),
            args: args.iter().map(|x| subst_expr(x, var, val)).collect(),
        },
        Stmt::Match { expr, arms } => Stmt::Match {
            expr: subst_expr(expr, var, val),
            arms: arms
                .iter()
                .map(|(p, b)| (p.clone(), b.iter().map(|x| subst_stmt(x, var, val)).collect()))
                .collect(),
        },
        Stmt::While { cond, body } => Stmt::While {
            cond: subst_expr(cond, var, val),
            body: body.iter().map(|x| subst_stmt(x, var, val)).collect(),
        },
        Stmt::For { var: fv, lo, hi, body } => {
            let inner = if fv.v == var {
                body.clone()
            } else {
                body.iter().map(|x| subst_stmt(x, var, val)).collect()
            };
            Stmt::For {
                var: fv.clone(),
                lo: subst_expr(lo, var, val),
                hi: subst_expr(hi, var, val),
                body: inner,
            }
        }
        Stmt::Return(Some(e)) => Stmt::Return(Some(subst_expr(e, var, val))),
        other => other.clone(),
    };
    sp(r, st.line, st.col)
}

/// flip a composition call: `g(x, ...)` ↔ `uncall g(x, ...)`.
fn invert_call_expr(e: &Sp<Expr>) -> Sp<Expr> {
    match &e.v {
        Expr::Call(g, args, named) if named.is_empty() => {
            sp(Expr::Uncall(g.clone(), args.clone()), e.line, e.col)
        }
        Expr::Uncall(g, args) => sp(
            Expr::Call(g.clone(), args.clone(), Vec::new()),
            e.line,
            e.col,
        ),
        _ => e.clone(),
    }
}

/// invert one host statement into `out`.
fn inv_hstmt(s: &Sp<Stmt>, out: &mut Vec<Sp<Stmt>>) {
    match &s.v {
        Stmt::Assign { name, op, expr } => {
            // `x = g(x, ...)` (forward composition) inverts to
            // `x = uncall g(x, ...)`, and vice versa. Compound updates
            // invert by op as before.
            let expr = if *op == AssignOp::Set {
                invert_call_expr(expr)
            } else {
                expr.clone()
            };
            out.push(sp(
                Stmt::Assign {
                    name: name.clone(),
                    op: inv_op(*op),
                    expr,
                },
                s.line,
                s.col,
            ));
        }
        Stmt::RevIf {
            test,
            assertion,
            then,
            els,
        } => {
            // `if t {S} else {T} fi a` — `a` is true iff the then-branch
            // ran. Inverse emits the else arm first: `if !a {inv(T)}
            // else {inv(S)} fi !t`. Because `a` and `t` agree, the arms
            // run under the same mutually exclusive guards as the
            // reverse of the forward gate sequence (else then, then).
            let mut it = Vec::new();
            inv_hblock(then, &mut it);
            let mut ie = Vec::new();
            inv_hblock(els, &mut ie);
            let l = s.line;
            let c = s.col;
            let not_a = sp(
                Expr::Unary(UnOp::Not, Box::new(assertion.clone())),
                l,
                c,
            );
            let not_t = sp(Expr::Unary(UnOp::Not, Box::new(test.clone())), l, c);
            out.push(sp(
                Stmt::RevIf {
                    test: not_a,
                    assertion: not_t,
                    then: ie,
                    els: it,
                },
                l,
                c,
            ));
        }
        Stmt::Swap { .. } => out.push(s.clone()), // self-inverse
        Stmt::Match { expr, arms } => {
            let mut iarms: Vec<(crate::ast::Pat, Vec<Sp<Stmt>>)> = Vec::with_capacity(arms.len());
            for (p, b) in arms {
                let mut ib: Vec<Sp<Stmt>> = Vec::new();
                inv_hblock(b, &mut ib);
                iarms.push((p.clone(), ib));
            }
            out.push(sp(Stmt::Match { expr: expr.clone(), arms: iarms }, s.line, s.col));
        }
        Stmt::For { var, lo, hi, body } => {
            let (Expr::Int(a), Expr::Int(b)) = (&lo.v, &hi.v) else {
                return;
            };
            for k in (*a..*b).rev() {
                let sub: Vec<Sp<Stmt>> = body.iter().map(|x| subst_stmt(x, &var.v, k)).collect();
                inv_hblock(&sub, out);
            }
        }
        // seed inits, pure lets (hoisted), discarded exprs, and the
        // return tail are all handled by the caller.
        _ => {}
    }
}

/// the seed expr a state var was declared with, as (var, field):
/// `var x = st` → (x, None); `var x = st.f` → (x, Some(f)).
fn seed_field(s: &Sp<Stmt>, state_arg: &str) -> Option<(String, Option<String>)> {
    if let Stmt::Let {
        name,
        mutable: true,
        expr,
        ..
    } = &s.v
    {
        match &expr.v {
            Expr::Ident(n) if *n == state_arg => {
                return Some((name.v.clone(), None));
            }
            Expr::Field(base, fname)
                if matches!(&base.v, Expr::Ident(n) if *n == state_arg) =>
            {
                return Some((name.v.clone(), Some(fname.v.clone())));
            }
            _ => {}
        }
    }
    None
}

/// derive the inverse `HFn` for a `rev host fn` that passed revck.
/// `structs` maps struct name → decl-order field names.
pub fn inverse_hfn(
    f: &HFn,
    structs: &std::collections::HashMap<String, Vec<String>>,
) -> Option<HFn> {
    if !f.rev || f.args.is_empty() {
        return None;
    }
    let ret = f.ret.clone()?;
    let (l, c) = (f.args[0].0.line, f.args[0].0.col);
    let state_arg = f.args[0].0.v.clone();

    let mut args = Vec::with_capacity(f.args.len());
    args.push((sp("out".to_string(), l, c), ret.clone()));
    args.extend(f.args[1..].iter().cloned());

    // state vars in declaration order, with their field (struct) or
    // scalar marker
    let seeds: Vec<(String, Option<String>)> = f
        .body
        .iter()
        .filter_map(|s| seed_field(s, &state_arg))
        .collect();

    let mut body: Vec<Sp<Stmt>> = Vec::with_capacity(f.body.len() + 2);
    // 1. re-seed every state var from `out` — scalar: `var v = out`;
    //    struct: `var x = out.<field>`
    for (vname, field) in &seeds {
        let seed_expr = match field {
            None => sp(Expr::Ident("out".to_string()), l, c),
            Some(fld) => sp(
                Expr::Field(
                    Box::new(sp(Expr::Ident("out".to_string()), l, c)),
                    sp(fld.clone(), l, c),
                ),
                l,
                c,
            ),
        };
        body.push(sp(
            Stmt::Let {
                name: sp(vname.clone(), l, c),
                hty: None,
                ty: None,
                mutable: true,
                expr: seed_expr,
            },
            l,
            c,
        ));
    }
    // 2. pure lets, forward order (time-invariant under revck rules)
    for s in &f.body {
        if let Stmt::Let {
            mutable: false, ..
        } = s.v
        {
            body.push(s.clone());
        }
    }
    // 3. reversed updates / inverted RevIfs, bounded while, context match
    inv_host_body(&f.body, &mut body);
    // 4. return — scalar: `return v`; struct: `return S { f: var, .. }`
    let tail = match &f.args[0].1.v {
        HTy::Struct(sname) => {
            let fields = structs.get(sname)?.clone();
            // var seeded from each field
            let mut lit_fields = Vec::with_capacity(fields.len());
            for fld in &fields {
                let var = seeds
                    .iter()
                    .find(|(_, sf)| sf.as_deref() == Some(fld.as_str()))
                    .map(|(v, _)| v.clone())?;
                lit_fields.push((
                    sp(fld.clone(), l, c),
                    sp(Expr::Ident(var), l, c),
                ));
            }
            sp(
                Stmt::Return(Some(sp(
                    Expr::StructLit(sp(sname.clone(), l, c), lit_fields),
                    l,
                    c,
                ))),
                l,
                c,
            )
        }
        _ => {
            let vname = seeds.first().map(|(v, _)| v.clone())?;
            sp(
                Stmt::Return(Some(sp(Expr::Ident(vname), l, c))),
                l,
                c,
            )
        }
    };
    body.push(tail);

    Some(HFn {
        name: format!("{}_inv", f.name),
        rev: true,
        args,
        ret: Some(f.args[0].1.clone()),
        det: f.det,
        caps: None,
        is_reflex: false,
        body,
    })
}

/// reversed non-let statements of the top-level body — seeds and
/// pure lets are already emitted, so skip them here.

/// Invert a host body while accounting for bounded loop counters and
/// context-dispatched matches. `while` is unrolled backward with the loop
/// counter substituted by its statically known value at each iteration;
/// counter declarations and updates are local scratch and are not emitted.
fn inv_host_body(stmts: &[Sp<Stmt>], out: &mut Vec<Sp<Stmt>>) {
    struct WP {
        counter: String,
        init: i64,
        step: i64,
        trips: usize,
        body: Vec<Sp<Stmt>>,
    }
    let mut cvals: std::collections::HashMap<String, i64> = std::collections::HashMap::new();
    let mut pre: Vec<std::collections::HashMap<String, i64>> = Vec::new();
    let mut plans: std::collections::HashMap<usize, WP> = std::collections::HashMap::new();
    for (i, s) in stmts.iter().enumerate() {
        pre.push(cvals.clone());
        match &s.v {
            Stmt::Let { name, mutable: true, expr, .. } => {
                if let Some(v) = crate::revck::const_int(expr) {
                    cvals.insert(name.v.clone(), v);
                }
            }
            Stmt::While { cond, body } => {
                let Some((counter, cmp, bound)) = crate::revck::loop_condition(cond) else { continue };
                let Some(&init) = cvals.get(&counter) else { continue };
                let Ok((step, _)) = crate::revck::loop_counter_step(body, &counter) else { continue };
                let Ok((trips, final_v)) = crate::revck::loop_trips(cmp, init, bound, step) else { continue };
                plans.insert(i, WP {
                    counter: counter.clone(),
                    init,
                    step,
                    trips,
                    body: body[..body.len().saturating_sub(1)].to_vec(),
                });
                cvals.insert(counter, final_v);
            }
            _ => {}
        }
    }
    for i in (0..stmts.len()).rev() {
        let s = &stmts[i];
        match &s.v {
            Stmt::Let { mutable: true, .. } => {}
            Stmt::While { .. } => {
                if let Some(p) = plans.get(&i) {
                    for k in (0..p.trips).rev() {
                        let val = p.init + (k as i64) * p.step;
                        let sub: Vec<Sp<Stmt>> = p.body.iter().map(|x| subst_stmt(x, &p.counter, val)).collect();
                        inv_hblock(&sub, out);
                    }
                }
            }
            _ => {
                let mut cs = s.clone();
                for (n, v) in &pre[i] {
                    if *n != "__never" {
                        cs = subst_stmt(&cs, n, *v);
                    }
                }
                inv_hstmt(&cs, out);
            }
        }
    }
}

/// Invert a tensor `rev fn` body: assignments/swaps, dual `fi`, constant
/// `for`, bounded counter `while`, and context-dispatched `match`.
fn inv_tensor_body(stmts: &[Sp<Stmt>], out: &mut Vec<Sp<Stmt>>) {
    struct WP { counter: String, init: i64, step: i64, trips: usize, body: Vec<Sp<Stmt>> }
    let mut cvals: std::collections::HashMap<String, i64> = std::collections::HashMap::new();
    let mut pre: Vec<std::collections::HashMap<String, i64>> = Vec::new();
    let mut plans: std::collections::HashMap<usize, WP> = std::collections::HashMap::new();
    for (i, s) in stmts.iter().enumerate() {
        pre.push(cvals.clone());
        match &s.v {
            Stmt::Let { name, mutable: true, expr, .. } => {
                if let Some(v) = crate::revck::const_int(expr) { cvals.insert(name.v.clone(), v); }
            }
            Stmt::While { cond, body } => {
                let Some((counter, cmp, bound)) = crate::revck::loop_condition(cond) else { continue };
                let Some(&init) = cvals.get(&counter) else { continue };
                let Ok((step, _)) = crate::revck::loop_counter_step(body, &counter) else { continue };
                let Ok((trips, final_v)) = crate::revck::loop_trips(cmp, init, bound, step) else { continue };
                plans.insert(i, WP { counter: counter.clone(), init, step, trips, body: body[..body.len().saturating_sub(1)].to_vec() });
                cvals.insert(counter, final_v);
            }
            _ => {}
        }
    }
    for i in (0..stmts.len()).rev() {
        let s = &stmts[i];
        match &s.v {
            Stmt::Assign { name, op, expr } => {
                out.push(sp(Stmt::Assign { name: name.clone(), op: inv_op(*op), expr: expr.clone() }, s.line, s.col));
            }
            Stmt::Swap { .. } => out.push(s.clone()),
            Stmt::RevIf { test, assertion, then, els } => {
                let mut it = Vec::new(); inv_tensor_body(then, &mut it);
                let mut ie = Vec::new(); inv_tensor_body(els, &mut ie);
                let not_a = sp(Expr::Unary(UnOp::Not, Box::new(assertion.clone())), s.line, s.col);
                let not_t = sp(Expr::Unary(UnOp::Not, Box::new(test.clone())), s.line, s.col);
                out.push(sp(Stmt::RevIf { test: not_a, assertion: not_t, then: ie, els: it }, s.line, s.col));
            }
            Stmt::Match { expr, arms } => {
                let mut iarms = Vec::new();
                for (p, b) in arms {
                    let mut ib = Vec::new(); inv_tensor_body(b, &mut ib);
                    iarms.push((p.clone(), ib));
                }
                out.push(sp(Stmt::Match { expr: expr.clone(), arms: iarms }, s.line, s.col));
            }
            Stmt::For { var, lo, hi, body } => {
                let (Expr::Int(a), Expr::Int(b)) = (&lo.v, &hi.v) else { continue };
                for k in (*a..*b).rev() {
                    let sub: Vec<Sp<Stmt>> = body.iter().map(|x| subst_stmt(x, &var.v, k)).collect();
                    inv_tensor_body(&sub, out);
                }
            }
            Stmt::While { .. } => {
                if let Some(p) = plans.get(&i) {
                    for k in (0..p.trips).rev() {
                        let val = p.init + (k as i64) * p.step;
                        let sub: Vec<Sp<Stmt>> = p.body.iter().map(|x| subst_stmt(x, &p.counter, val)).collect();
                        inv_tensor_body(&sub, out);
                    }
                }
            }
            Stmt::Let { .. } | Stmt::Expr(_) | Stmt::Return(_) | Stmt::Break | Stmt::Continue => {}
            _ => {
                let mut cs = s.clone();
                for (n, v) in &pre[i] { cs = subst_stmt(&cs, n, *v); }
                if let Stmt::Assign { name, op, expr } = &cs.v {
                    out.push(sp(Stmt::Assign { name: name.clone(), op: inv_op(*op), expr: expr.clone() }, cs.line, cs.col));
                }
            }
        }
    }
}
