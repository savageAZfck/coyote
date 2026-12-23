use coyote::parser::parse;
use coyote::revck;

fn check(src: &str) -> Result<(), String> {
    let ast = parse(src).map_err(|d| d.to_string())?;
    revck::check(&ast).map_err(|d| d.to_string())
}

#[test]
fn host_bounded_while_is_accepted() {
    let src = r#"
rev host fn bump(st: i64, k: i64) -> i64 {
    var v = st;
    var i = 0;
    while i < 4 {
        v += k;
        i += 1;
    }
    return v;
}
"#;
    check(src).expect("bounded while should pass revck");
}

#[test]
fn host_unbounded_while_still_rejected() {
    let src = r#"
rev host fn bump(st: i64, k: i64) -> i64 {
    var v = st;
    while v < k {
        v += 1;
    }
    return v;
}
"#;
    let e = check(src).expect_err("state-dependent while is not bijective");
    assert!(e.contains("counter") || e.contains("bound"), "{e}");
}

#[test]
fn host_context_match_is_accepted() {
    let src = r#"
rev host fn sw(st: i64, k: i64) -> i64 {
    var v = st;
    match bitand(k, 1) {
        0 => { v += k; }
        _ => { v ^= 12345; }
    }
    return v;
}
"#;
    check(src).expect("context-dispatched match should pass revck");
}

#[test]
fn host_state_match_is_rejected() {
    let src = r#"
rev host fn sw(st: i64, k: i64) -> i64 {
    var v = st;
    match v {
        0 => { v += k; }
        _ => { v ^= 12345; }
    }
    return v;
}
"#;
    let e = check(src).expect_err("state-dispatched match must fail");
    assert!(e.contains("context") || e.contains("state"), "{e}");
}

#[test]
fn struct_state_composition_type_checked() {
    let ok = r#"
struct Inner { x: i64, y: i64 }
struct Outer { inner: Inner, t: i64 }
rev host fn rotate(st: Inner, k: i64) -> Inner {
    var x = st.x;
    var y = st.y;
    x ^= k;
    y += x;
    return Inner { x: x, y: y };
}
rev host fn outer_step(st: Outer, k: i64) -> Outer {
    var inner = st.inner;
    var t = st.t;
    inner = rotate(inner, k);
    t += 1;
    return Outer { inner: inner, t: t };
}
"#;
    check(ok).expect("struct-state callee composition should be accepted");

    let bad = r#"
struct Other { a: i64 }
struct Inner { x: i64 }
rev host fn rotate(st: Inner, k: i64) -> Inner {
    var x = st.x;
    x += k;
    return Inner { x: x };
}
struct Outer { inner: Other }
rev host fn outer_step(st: Outer, k: i64) -> Outer {
    var inner = st.inner;
    inner = rotate(inner, k);
    return Outer { inner: inner };
}
"#;
    let e = check(bad).expect_err("mismatched struct state must be rejected");
    assert!(e.contains("incompatible") || e.contains("type"), "{e}");
}

#[test]
fn tensor_rev_accepts_bounded_for_and_switch() {
    // `switch` lowers to `Stmt::Match`; revck now checks its dispatch is
    // context-only instead of rejecting the construct outright.
    let src = r#"
rev fn tstep(st: f16[4], k: f16[4]) -> f16[4] {
    var y = st;
    for i in 0..4 {
        let q = 1;
    }
    switch 1 {
        1 => { y ^= k; }
        _ => { y ^= k; }
    }
    y
}
"#;
    check(src).expect("constant for + context switch should pass tensor revck");
}

#[test]
fn struct_state_composition_roundtrips_in_vm() {
    use coyote::typeck;
    use coyote::vm::Vm;
    let src = r#"
struct Inner { x: i64, y: i64 }
struct Outer { inner: Inner, t: i64 }
rev host fn rotate(st: Inner, k: i64) -> Inner {
    var x = st.x;
    var y = st.y;
    x ^= k;
    y += x;
    return Inner { x: x, y: y };
}
rev host fn outer_step(st: Outer, k: i64) -> Outer {
    var inner = st.inner;
    var t = st.t;
    inner = rotate(inner, k);
    t += 1;
    return Outer { inner: inner, t: t };
}
host fn main() -> i64 {
    let msg = Outer { inner: Inner { x: 11, y: 29 }, t: 7 };
    let ct = outer_step(msg, 12345);
    let back = uncall outer_step(ct, 12345);
    if back.inner.x == msg.inner.x && back.inner.y == msg.inner.y && back.t == msg.t { return 1; }
    return 0;
}
"#;
    let ast = parse(src).map_err(|d| d.to_string()).unwrap();
    let ck = typeck::check_all(&ast).map_err(|d| d.to_string()).unwrap();
    let host = ck.host.ok_or("no host program").unwrap();
    let mut vm = Vm::new(&host, vec![], "test").map_err(|e| e.to_string()).unwrap();
    let v = vm.call_fn("main", vec![]).map_err(|e| e.to_string()).unwrap();
    assert_eq!(vm.stringify(&v), "1");
}

#[test]
fn host_bounded_while_forward_eval() {
    use coyote::typeck;
    use coyote::vm::{Val, Vm};
    let src = r#"
rev host fn bump(st: i64, k: i64) -> i64 {
    var v = st;
    var i = 0;
    while i < 4 {
        v += k;
        i += 1;
    }
    return v;
}
host fn main() -> i64 { return bump(10, 3); }
"#;
    let ast = parse(src).unwrap();
    let ck = typeck::check_all(&ast).unwrap();
    let host = ck.host.unwrap();
    let mut vm = Vm::new(&host, vec![], "test").unwrap();
    let v = vm.call_fn("main", vec![]).unwrap();
    assert_eq!(vm.stringify(&v), "22");
    let _ = Val::I(0);
}
