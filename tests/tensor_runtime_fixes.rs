//! Runtime tensor control flow: elementwise comparisons, dynamic select,
//! runtime-bound loops, and runtime indexing.

use coyote::eval::Evaluator;
use coyote::lower;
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

fn lower_main(src: &str) -> Result<String, String> {
    let ast = parse(src).map_err(|d| d.to_string())?;
    let checked = check_all(&ast).map_err(|d| d.to_string())?;
    let (_, prog) = checked
        .ane
        .iter()
        .find(|(name, _)| name == "main")
        .ok_or_else(|| "no main program".to_string())?;
    let out = lower::lower(prog, ".", "test").map_err(|d| d.to_string())?;
    Ok(out.mil)
}

#[test]
fn dynamic_scalar_condition_selects_branch() {
    let src = r#"
io x: in f16[4]
io y: out f16[4]
fn main(x: f16[4]) -> f16[4] {
    if x[0] < 1.0 { x } else { x * 2.0 }
}
"#;
    let low = eval_tensor(src, &[("x", vec![0.0, 2.0, 3.0, 4.0])]).unwrap();
    assert_eq!(low, vec![0.0, 2.0, 3.0, 4.0]);
    let hi = eval_tensor(src, &[("x", vec![1.0, 2.0, 3.0, 4.0])]).unwrap();
    assert_eq!(hi, vec![2.0, 4.0, 6.0, 8.0]);
}

#[test]
fn elementwise_tensor_condition_selects_lanes() {
    let src = r#"
io x: in f16[4]
io y: out f16[4]
fn main(x: f16[4]) -> f16[4] {
    if x < 2.0 { x } else { x * 10.0 }
}
"#;
    let out = eval_tensor(src, &[("x", vec![1.0, 2.0, 0.5, 3.0])]).unwrap();
    assert_eq!(out, vec![1.0, 20.0, 0.5, 30.0]);
}

#[test]
fn runtime_comparisons_and_boolean_ops() {
    let src = r#"
io x: in f16[4]
io y: out i32[4]
fn main(x: f16[4]) -> i32[4] {
    (x > 1.0) && !(x == 2.0)
}
"#;
    let out = eval_tensor(src, &[("x", vec![0.0, 2.0, 3.0, 1.0])]).unwrap();
    assert_eq!(out, vec![0.0, 0.0, 1.0, 0.0]);
}

#[test]
fn runtime_for_bound_and_runtime_index() {
    let src = r#"
io x: in f16[4]
io y: out f16[4]
fn main(x: f16[4]) -> f16[4] {
    var y = x;
    let n = x[0];
    for i in 0..n {
        let q = x[i];
        y = y + x;
    }
    y
}
"#;
    let out = eval_tensor(src, &[("x", vec![2.0, 1.0, 2.0, 3.0])]).unwrap();
    assert_eq!(out, vec![6.0, 3.0, 6.0, 9.0]);
}

#[test]
fn constant_let_bound_for_unrolls() {
    let src = r#"
io x: in f16[4]
io y: out f16[4]
fn main(x: f16[4]) -> f16[4] {
    let n = 4;
    for i in 0..n { let q = x[i]; }
    x
}
"#;
    let out = eval_tensor(src, &[("x", vec![1.0, 2.0, 3.0, 4.0])]).unwrap();
    assert_eq!(out, vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn ane_lowering_emits_runtime_comparison_and_select() {
    let src = r#"
io x: in f16[4]
io y: out f16[4]
fn main(x: f16[4]) -> f16[4] {
    if x[0] < 1.0 { x } else { x * 2.0 }
}
"#;
    let mil = lower_main(src).unwrap();
    assert!(mil.contains("less("), "{mil}");
    assert!(mil.contains("select("), "{mil}");
}
