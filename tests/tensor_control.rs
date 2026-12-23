//! Tensor-stratum control flow: constant `for` unrolling, compile-time
//! `if`/`fi` folding, and `uncall` of derived tensor inverses.

use coyote::eval::Evaluator;
use coyote::parser::parse;
use coyote::typeck::check_all;
use std::collections::HashMap;

fn eval_tensor(src: &str, input: &[(&str, Vec<f32>)]) -> Result<Vec<f32>, String> {
    let ast = parse(src).map_err(|d| d.to_string())?;
    let checked = check_all(&ast).map_err(|d| d.to_string())?;
    let (_, prog) = checked
        .ane
        .iter()
        .find(|(name, _)| name == "main")
        .ok_or_else(|| "no main program".to_string())?;
    let mut inputs = HashMap::new();
    for (k, v) in input {
        inputs.insert((*k).to_string(), v.clone());
    }
    let mut ev = Evaluator::new(prog);
    ev.run(&inputs).map_err(|d| d.to_string())
}

#[test]
fn constant_for_unrolls_and_indexes() {
    let src = r#"
io x: in f16[4]
io y: out f16[4]
fn main(x: f16[4]) -> f16[4] {
    for i in 0..4 {
        let q = x[i];
    }
    x
}
"#;
    let out = eval_tensor(src, &[("x", vec![1.0, 2.0, 3.0, 4.0])]).unwrap();
    assert_eq!(out, vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn compile_time_if_and_fi_fold() {
    let if_src = r#"
io x: in f16[4]
io y: out f16[4]
fn main(x: f16[4]) -> f16[4] {
    if 2 < 3 { x * 2.0 } else { x }
}
"#;
    let out = eval_tensor(if_src, &[("x", vec![1.0, 2.0, 3.0, 4.0])]).unwrap();
    assert_eq!(out, vec![2.0, 4.0, 6.0, 8.0]);

    let fi_src = r#"
io x: in f16[4]
io y: out f16[4]
fn main(x: f16[4]) -> f16[4] {
    if 1 < 2 { x * 2.0 } else { x } fi 1 < 2
}
"#;
    let out = eval_tensor(fi_src, &[("x", vec![1.0, 2.0, 3.0, 4.0])]).unwrap();
    assert_eq!(out, vec![2.0, 4.0, 6.0, 8.0]);
}

#[test]
fn dynamic_tensor_control_flow_runs() {
    let if_src = r#"
io x: in f16[4]
io y: out f16[4]
fn main(x: f16[4]) -> f16[4] {
    if x[0] < 1.0 { x } else { x * 2.0 }
}
"#;
    let out = eval_tensor(if_src, &[("x", vec![1.0, 2.0, 3.0, 4.0])]).unwrap();
    assert_eq!(out, vec![2.0, 4.0, 6.0, 8.0]);
    let out = eval_tensor(if_src, &[("x", vec![0.0, 2.0, 3.0, 4.0])]).unwrap();
    assert_eq!(out, vec![0.0, 2.0, 3.0, 4.0]);

    let for_src = r#"
io x: in f16[4]
io y: out f16[4]
fn main(x: f16[4]) -> f16[4] {
    let n = 4;
    let total = 0.0;
    for i in 0..n { total += x[i]; }
    x
}
"#;
    let out = eval_tensor(for_src, &[("x", vec![1.0, 2.0, 3.0, 4.0])]).unwrap();
    assert_eq!(out, vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn tensor_uncall_roundtrips_derived_inverse() {
    let src = r#"
rev fn tadd(st: i64[4], k: i64[4]) -> i64[4] {
    var y = st;
    y += k;
    y
}
io s: in i64[4]
io k: in i64[4]
io o: out i64[4]
fn main(s: i64[4], k: i64[4]) -> i64[4] {
    let y = tadd(s, k);
    uncall tadd(y, k)
}
"#;
    let s = vec![1.0, -2.0, 300.0, 4000.0];
    let k = vec![10.0, 20.0, -30.0, 400.0];
    let out = eval_tensor(src, &[("s", s.clone()), ("k", k)]).unwrap();
    assert_eq!(out, s);
}

#[test]
fn tensor_uncall_requires_rev_fn() {
    let src = r#"
io x: in f16[4]
io y: out f16[4]
fn plain(x: f16[4]) -> f16[4] { x }
fn main(x: f16[4]) -> f16[4] {
    uncall plain(x)
}
"#;
    let e = eval_tensor(src, &[("x", vec![1.0, 2.0, 3.0, 4.0])])
        .err()
        .expect("uncall on non-rev fn must fail");
    assert!(e.contains("rev fn"), "{e}");
}
