//! Regression tests for the language-surface gaps: real AST traits/impls,
//! explicit generic metadata, richer patterns, broad method dispatch,
//! early-return block closures, immediate closure calls, and by-value capture.

use coyote::ast::Decl;
use coyote::parser;
use coyote::typeck;
use coyote::vm::{Val, Vm};

fn run(src: &str, f: &str, args: Vec<Val>) -> Result<String, String> {
    let ast = parser::parse(src).map_err(|d| d.to_string())?;
    let ck = typeck::check_all(&ast).map_err(|d| d.to_string())?;
    let host = ck.host.ok_or_else(|| "no host program".to_string())?;
    let mut vm = Vm::new(&host, vec![], "test").map_err(|e| e.to_string())?;
    let v = vm.call_fn(f, args).map_err(|e| e.to_string())?;
    Ok(vm.stringify(&v))
}

#[test]
fn traits_and_impls_are_real_ast_declarations() {
    let src = r#"
struct Point { x: i64, y: i64 }
trait Addable {
    fn add(self: Self, other: Self) -> Self;
    fn norm2(self: Self) -> i64;
}
impl Addable for Point {
    fn add(self: Point, other: Point) -> Point {
        return Point { x: self.x + other.x, y: self.y + other.y };
    }
    fn norm2(self: Point) -> i64 { return self.x * self.x + self.y * self.y; }
}
"#;
    let ast = parser::parse(src).expect("parse");
    let tr = ast
        .decls
        .iter()
        .find_map(|d| match d {
            Decl::Trait(t) => Some(t),
            _ => None,
        })
        .expect("Decl::Trait present");
    assert_eq!(tr.name.v, "Addable");
    assert_eq!(tr.methods.len(), 2);
    assert_eq!(tr.methods[0].name.v, "add");
    assert_eq!(tr.methods[0].args.len(), 2);
    assert!(tr.methods[0].ret.is_some());
    let im = ast
        .decls
        .iter()
        .find_map(|d| match d {
            Decl::Impl(i) => Some(i),
            _ => None,
        })
        .expect("Decl::Impl present");
    assert_eq!(im.trait_name.as_ref().map(|x| x.v.as_str()), Some("Addable"));
    assert_eq!(im.methods.len(), 2);
}

#[test]
fn generic_host_fn_metadata_is_explicit_and_not_a_fake_capability() {
    let src = r#"
host fn id<T>(x: T) -> T { return x; }
host fn main() -> i64 { return id(7); }
"#;
    let ast = parser::parse(src).expect("parse");
    let (func, tps) = ast
        .decls
        .iter()
        .find_map(|d| match d {
            Decl::GenericHostFn { func, typarams } => Some((func, typarams)),
            _ => None,
        })
        .expect("Decl::GenericHostFn present");
    assert_eq!(tps.iter().map(|t| t.v.as_str()).collect::<Vec<_>>(), vec!["T"]);
    if let Some(caps) = &func.v.caps {
        assert!(
            !caps.iter().any(|c| c.v.starts_with("$type$")),
            "fake type capability leaked: {:?}",
            caps
        );
    }
    assert_eq!(run(src, "main", vec![]).unwrap(), "7");
}

#[test]
fn nested_generic_instantiation_uses_explicit_metadata() {
    let src = r#"
host fn inner<T>(x: T) -> i64 { return 1; }
host fn outer<T>(x: T) -> i64 { return inner([x]) + inner(x); }
host fn main() -> i64 { return outer(7); }
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "2");
}

#[test]
fn non_regular_polymorphic_recursion_reports_exact_limit() {
    let src = r#"
host fn grow<T>(x: T, n: i64) -> i64 {
    if n == 0 { return 0; }
    return 1 + grow([x], n - 1);
}
host fn main() -> i64 { return grow(1, 2); }
"#;
    let e = run(src, "main", vec![]).unwrap_err();
    assert!(e.contains("instantiation depth exceeded"), "{e}");
    assert!(e.contains("128"), "{e}");
}

#[test]
fn range_binding_and_struct_patterns_work() {
    let src = r#"
struct Inner { a: i64, b: i64 }
struct Point { x: i64, inner: Inner }
host fn classify(n: i64) -> i64 {
    match n {
        0..10 => { return 1; }
        10..=20 => { return 2; }
        v => { return v + 100; }
    }
}
host fn unpack(p: Point) -> i64 {
    match p {
        Point { x: 1, inner: Inner { a: y, b: 2 } } => { return y; }
        Point { x: z, inner: _ } => { return z * 10; }
    }
}
host fn main() -> i64 {
    let p = Point { x: 1, inner: Inner { a: 7, b: 2 } };
    let q = Point { x: 3, inner: Inner { a: 9, b: 4 } };
    return classify(5) + classify(15) + classify(250) + unpack(p) + unpack(q);
}
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "390");
}

#[test]
fn methods_dispatch_on_primitives_and_vecs() {
    let src = r#"
trait Twice { fn twice(self: Self) -> Self; }
impl Twice for i64 {
    fn twice(self: i64) -> i64 { return self * 2; }
}
impl [i64] {
    fn head(self: [i64]) -> i64 { return self[0]; }
}
host fn main() -> i64 {
    let n = 5;
    let v: [i64] = [7, 8];
    return n.twice() + v.head();
}
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "17");
}

#[test]
fn block_closure_allows_early_top_level_return() {
    let src = r#"
host fn main() -> i64 {
    let f = |x: i64| {
        return x + 1;
        let y = x + 2;
        return y;
    };
    return f(4);
}
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "5");
}

#[test]
fn immediate_closure_call_runs_without_a_binding() {
    let src = r#"
host fn main() -> i64 {
    let a = (|x: i64| x * 3)(4);
    let b = (|x| x + 2)(5);
    return a + b;
}
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "19");
}

#[test]
fn closure_captures_are_by_value_at_creation() {
    let src = r#"
host fn main() -> i64 {
    var k = 10;
    let f = |x| x + k;
    k = 20;
    return f(5);
}
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "15");
}
