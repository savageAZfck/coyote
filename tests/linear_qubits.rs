use coyote::lower::sha256_hex;
use coyote::parser;
use coyote::typeck;
use coyote::vm::{Val, Vm};

fn check(src: &str) -> Result<(), String> {
    let ast = parser::parse(src).map_err(|d| d.to_string())?;
    typeck::check_all(&ast)
        .map(|_| ())
        .map_err(|d| d.to_string())
}

fn rejects(src: &str) -> String {
    match check(src) {
        Ok(()) => panic!("expected rejection:\n{src}"),
        Err(e) => e,
    }
}

fn vm_of(src: &str) -> Vm {
    let ast = parser::parse(src).expect("parse");
    let checked = typeck::check_all(&ast).expect("check");
    let host = checked.host.expect("host stratum");
    Vm::new(&host, Vec::new(), &sha256_hex(src.as_bytes())).expect("vm")
}

#[test]
fn qubit_and_qreg_move_chain_passes() {
    check(
        "host fn pass_q(q: Qubit) -> Qubit { return q; }
         host fn chain(q: Qubit) -> Qubit { let a = q; let b = a; return b; }
         host fn pass_r(r: QReg<4>) -> QReg<4> { return r; }
         host fn main() -> i64 { return 0; }\n",
    )
    .unwrap();
}

#[test]
fn qubit_use_after_move_is_rejected() {
    let e = rejects(
        "host fn bad(q: Qubit) -> Qubit {
             let a = q;
             let b = q;
             return b;
         }
         host fn main() -> i64 { return 0; }\n",
    );
    assert!(e.contains("use after move"), "diag was: {e}");
}

#[test]
fn qubit_double_use_in_calls_is_rejected() {
    let e = rejects(
        "host fn pass_q(q: Qubit) -> Qubit { return q; }
         host fn bad(q: Qubit) -> Qubit {
             let a = pass_q(q);
             let b = pass_q(q);
             return a;
         }
         host fn main() -> i64 { return 0; }\n",
    );
    assert!(e.contains("use after move"), "diag was: {e}");
}

#[test]
fn qubit_local_clone_is_rejected() {
    let e = rejects(
        "host fn bad(q: Qubit) -> Qubit {
             let a = q;
             let b = a;
             return a;
         }
         host fn main() -> i64 { return 0; }\n",
    );
    assert!(e.contains("use after move"), "diag was: {e}");
}

#[test]
fn qubit_must_be_consumed_or_returned() {
    let e = rejects(
        "host fn bad(q: Qubit) -> i64 { return 0; }
         host fn main() -> i64 { return 0; }\n",
    );
    assert!(e.contains("linear value"), "diag was: {e}");
}

#[test]
fn qreg_width_mismatch_is_rejected() {
    let e = rejects(
        "host fn bad(r: QReg<4>) -> QReg<8> { return r; }
         host fn main() -> i64 { return 0; }\n",
    );
    assert!(e.contains("QReg<4>") && e.contains("QReg<8>"), "diag was: {e}");
}

#[test]
fn qreg_zero_width_is_rejected_by_parser() {
    let e = parser::parse("host fn bad(r: QReg<0>) -> i64 { return 0; }\n")
        .err()
        .expect("QReg<0> should fail")
        .to_string();
    assert!(e.contains("width must be positive"), "diag was: {e}");
}

#[test]
fn vm_moves_linear_qubit_and_qreg_values() {
    let mut vm = vm_of(
        "host fn pass_q(q: Qubit) -> Qubit { return q; }
         host fn pass_r(r: QReg<4>) -> QReg<4> { return r; }
         host fn main() -> i64 { return 0; }\n",
    );
    match vm.call_fn("pass_q", vec![Val::Qubit(7)]).unwrap() {
        Val::Qubit(h) => assert_eq!(h, 7),
        _ => panic!("expected Qubit return"),
    }
    match vm.call_fn("pass_r", vec![Val::QReg(9, 4)]).unwrap() {
        Val::QReg(h, n) => {
            assert_eq!(h, 9);
            assert_eq!(n, 4);
        }
        _ => panic!("expected QReg return"),
    }
}

#[test]
fn explicit_cx_and_uncompute_consume_linear_values() {
    check(
        "host fn entangle(a: Qubit, b: Qubit) -> QReg<2> { return cx(h(a), b); }
         host fn clean() -> i64 {
             let a = ancilla();
             uncompute(a);
             return 0;
         }
         host fn main() -> i64 { return 0; }\n",
    )
    .unwrap();
}

#[test]
fn cx_self_fanout_is_rejected() {
    let e = rejects(
        "host fn bad(q: Qubit) -> QReg<2> { return cx(q, q); }
         host fn main() -> i64 { return 0; }\n",
    );
    assert!(e.contains("use after move"), "diag was: {e}");
}

#[test]
fn measure_consumes_qubit() {
    let e = rejects(
        "host fn bad(q: Qubit) -> Qubit {
             let c = measure(q);
             return h(q);
         }
         host fn main() -> i64 { return 0; }\n",
    );
    assert!(e.contains("use after move"), "diag was: {e}");
    check(
        "host fn good(q: Qubit) -> i64 { return measure(q); }
         host fn main() -> i64 { return 0; }\n",
    )
    .unwrap();
}

#[test]
fn ancilla_scope_leak_is_rejected() {
    let e = rejects(
        "host fn bad() -> i64 {
             let a = ancilla();
             return 0;
         }
         host fn main() -> i64 { return 0; }\n",
    );
    assert!(
        e.contains("linear value `a` must be consumed or returned"),
        "diag was: {e}"
    );
}

#[test]
fn vm_runs_linear_quantum_gate_moves() {
    let mut vm = vm_of(
        "host fn main() -> i64 {
             let a = ancilla();
             let b = ancilla();
             let r = cx(h(a), x(b));
             let r = qreg_cx(r, 0, 1);
             return qreg_measure(r, 0);
         }\n",
    );
    assert!(matches!(vm.call_fn("main", Vec::new()).unwrap(), Val::I(0)));
}

#[test]
fn qreg_width_and_index_bounds_are_enforced() {
    let e = rejects(
        "host fn bad(r: QReg<4>) -> QReg<4> { return qreg_cx(r, 0, 4); }
         host fn main() -> i64 { return 0; }\n",
    );
    assert!(e.contains("out of bounds"), "diag was: {e}");
    let e = rejects(
        "host fn bad(r: QReg<4>) -> i64 { return qreg_measure(r, 4); }
         host fn main() -> i64 { return 0; }\n",
    );
    assert!(e.contains("out of bounds"), "diag was: {e}");
}

#[test]
fn linear_quantum_lowers_to_wasm() {
    let src = "host fn main() -> i64 {
         let a = ancilla();
         let b = ancilla();
         let r = cx(h(a), x(b));
         let r = qreg_cx(r, 0, 1);
         let c = qreg_measure(r, 0);
         return c;
     }\n";
    let bytes = coyote::compile_to_wasm(src).expect("wasm lowering");
    assert_eq!(&bytes[..4], b"\0asm");
    assert!(bytes.len() > 50);
}

#[test]
fn linear_quantum_lowers_to_real_gate_dag() {
    let src = "host fn entangle(a: Qubit, b: Qubit) -> QReg<2> { return cx(h(a), b); }
         host fn main() -> i64 {
             let a = ancilla();
             let b = ancilla();
             let r = entangle(a, b);
             let r = qreg_cx(r, 0, 1);
             return qreg_measure(r, 1);
         }\n";
    let ast = parser::parse(src).expect("parse");
    let checked = typeck::check_all(&ast).expect("check");
    let dag = checked.quantum.expect("quantum gate DAG");
    let kinds: Vec<_> = dag.gates.iter().map(|g| g.kind).collect();
    assert_eq!(
        kinds,
        vec![
            coyote::quantum::QuantumGateKind::Alloc,
            coyote::quantum::QuantumGateKind::Alloc,
            coyote::quantum::QuantumGateKind::H,
            coyote::quantum::QuantumGateKind::Cx,
            coyote::quantum::QuantumGateKind::Cx,
            coyote::quantum::QuantumGateKind::Measure,
        ],
        "gates: {kinds:?}"
    );
    assert_eq!(dag.n_wires, 2);
    assert_eq!(dag.return_cbit, Some(0));
    // Gate nodes form a real dependency DAG over wires, not pass-through handles.
    let cx = dag.gates.iter().find(|g| g.kind == coyote::quantum::QuantumGateKind::Cx).unwrap();
    assert!(!cx.deps.is_empty());
    assert_eq!(cx.wire2, Some(1));
}

#[test]
fn uncompute_lowers_to_inverse_gate_sequence() {
    let src = "host fn main() -> i64 {
             let a = ancilla();
             let a = s(a);
             let a = t(a);
             let a = x(a);
             uncompute(a);
             return 0;
         }\n";
    let ast = parser::parse(src).expect("parse");
    let checked = typeck::check_all(&ast).expect("check");
    let dag = checked.quantum.expect("quantum gate DAG");
    let kinds: Vec<_> = dag.gates.iter().map(|g| g.kind).collect();
    use coyote::quantum::QuantumGateKind::*;
    assert_eq!(kinds, vec![Alloc, S, T, X, X, Tdg, Sdg, Uncompute]);
}
