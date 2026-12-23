//! Regression tests for quantum VM lifetime/measurement fixes and closure
//! snapshot/resume support.

use coyote::lower::sha256_hex;
use coyote::parser;
use coyote::typeck;
use coyote::vm::Vm;

fn vm_of(src: &str) -> Vm {
    let ast = parser::parse(src).expect("parse");
    let checked = typeck::check_all(&ast).expect("check");
    let host = checked.host.expect("host stratum");
    Vm::new(&host, Vec::new(), &sha256_hex(src.as_bytes())).expect("vm")
}

fn temp_snap(tag: &str) -> String {
    format!("/tmp/coyote_{tag}_{}.bin", std::process::id())
}

#[test]
fn snapshot_resume_preserves_live_closure_and_captures() {
    let path = temp_snap("closure");
    let _ = std::fs::remove_file(&path);
    let src = format!(
        r#"
host fn main() -> i64 {{
    let k = 10;
    let f = |x| x + k;
    migrate("{path}");
    return f(32);
}}
"#
    );
    let mut first = vm_of(&src);
    let out = first.run_main().expect("first run with live closure");
    match out {
        coyote::vm::Val::I(n) => assert_eq!(n, 42),
        _ => panic!("expected i64 42, got non-i64"),
    }
    assert!(std::path::Path::new(&path).exists(), "snapshot was written");

    let mut second = vm_of(&src);
    second.resume(&path).expect("resume snapshot with closure");
    let resumed = second.run_resumed().expect("run resumed closure");
    match resumed {
        coyote::vm::Val::I(n) => assert_eq!(n, 42),
        _ => panic!("expected resumed i64 42, got non-i64"),
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn measured_qubit_program_runs() {
    let src = r#"
host fn main() -> i64 {
    let q = ancilla();
    return measure(q);
}
"#;
    let mut vm = vm_of(src);
    let out = vm.run_main().expect("quantum measurement program");
    assert!(matches!(out, coyote::vm::Val::I(0) | coyote::vm::Val::I(1)));
}
