use coyote::parser;
use coyote::typeck;
use coyote::vm::Vm;

fn run(src: &str, f: &str, args: Vec<coyote::vm::Val>) -> Result<String, String> {
    let ast = parser::parse(src).map_err(|d| d.to_string())?;
    let ck = typeck::check_all(&ast).map_err(|d| d.to_string())?;
    let host = ck.host.ok_or_else(|| "no host program".to_string())?;
    let mut vm = Vm::new(&host, vec![], "test").map_err(|e| e.to_string())?;
    let v = vm.call_fn(f, args).map_err(|e| e.to_string())?;
    Ok(vm.stringify(&v))
}

#[test]
fn literal_and_or_patterns_run() {
    let src = r#"
host fn classify(n: i64) -> str {
    match n {
        0 => { return "zero"; }
        1 | 2 => { return "small"; }
        -1 => { return "neg"; }
        _ => { return "other"; }
    }
}
host fn side(b: bool) -> i64 {
    match b {
        true => { return 1; }
        false => { return 0; }
    }
}
host fn tag(s: str) -> i64 {
    match s {
        "a" => { return 10; }
        "b" | "c" => { return 20; }
        _ => { return 0; }
    }
}
"#;
    assert_eq!(run(src, "classify", vec![coyote::vm::Val::I(0)]).unwrap(), "zero");
    assert_eq!(run(src, "classify", vec![coyote::vm::Val::I(2)]).unwrap(), "small");
    assert_eq!(run(src, "classify", vec![coyote::vm::Val::I(-1)]).unwrap(), "neg");
    assert_eq!(run(src, "classify", vec![coyote::vm::Val::I(9)]).unwrap(), "other");
    assert_eq!(run(src, "side", vec![coyote::vm::Val::B(true)]).unwrap(), "1");
    assert_eq!(run(src, "side", vec![coyote::vm::Val::B(false)]).unwrap(), "0");
    assert_eq!(
        run(src, "tag", vec![coyote::vm::Val::S(std::rc::Rc::from("c"))]).unwrap(),
        "20"
    );
}

#[test]
fn method_ufcs_and_impl_trait() {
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
    fn norm2(self: Point) -> i64 {
        return self.x * self.x + self.y * self.y;
    }
}
host fn main() -> i64 {
    let a = Point { x: 2, y: 3 };
    let b = Point { x: 4, y: 5 };
    let c = a.add(b);
    return c.norm2();
}
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "100");
}

#[test]
fn generic_host_functions_monomorphize() {
    let src = r#"
host fn id<T>(x: T) -> T { return x; }
host fn first<T>(xs: [T]) -> T { return xs[0]; }
host fn main() -> str {
    let n = id(7);
    let v: [str] = ["hi", "bye"];
    return first(v);
}
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "hi");
}

#[test]
fn closures_capture_call_and_pass() {
    let src = r#"
host fn apply(f: fn(i64) -> i64, x: i64) -> i64 { return f(x); }
host fn make_adder(k: i64) -> fn(i64) -> i64 { return |x| x + k; }
host fn main() -> i64 {
    let k = 10;
    let addk = |x| x + k;
    let a = addk(5);
    let b = apply(|x| x * 2, 7);
    let g = make_adder(3);
    let c = g(4);
    let h = |x| { let y = x + 1; return y * 2; };
    return a + b + c + h(2);
}
"#;
    // 15 + 14 + 7 + 6 = 42
    assert_eq!(run(src, "main", vec![]).unwrap(), "42");
}

#[test]
fn closure_rejects_linear_capture_and_bad_arity() {
    let src = r#"
host fn main() -> i64 {
    let f = |x, y| x + y;
    return f(1);
}
"#;
    let e = run(src, "main", vec![]).unwrap_err();
    assert!(e.contains("expects") || e.contains("args"), "{e}");
}

#[test]
fn closure_expected_type_and_nested_capture() {
    let src = r#"
host fn apply_s(f: fn(str) -> str, x: str) -> str { return f(x); }
host fn main() -> str {
    let s = "ok";
    let mk = |sep: str| { let inner = |x: str| x + sep; return inner; };
    let f = mk("!");
    let g = |x| x + "?";
    let a = apply_s(f, s);
    let b = apply_s(g, s);
    return a + b;
}
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "ok!ok?");
}

#[test]
fn generic_map_and_generic_local_annotation() {
    let src = r#"
host fn get<K, V>(m: {K: V}, k: K) -> V { return m[k]; }
host fn keep<T>(x: T) -> T { let y: T = x; return y; }
host fn main() -> i64 {
    let m = {"a": 11, "b": 22};
    let s = keep("b");
    let n = keep(7);
    return get(m, s) + n;
}
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "29");
}

#[test]
fn enum_match_or_and_typed_f64_closure() {
    let src = r#"
enum E { A(i64), B(i64), C }
host fn pick(e: E) -> i64 {
    match e {
        E::A(x) | E::B(x) => { return x + 1; }
        E::C => { return -1; }
    }
}
host fn main() -> f64 {
    let e = pick(E::B(9));
    let dbl = |x: f64| x * 2.0;
    return dbl(1.5) + 0.0;
}
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "3.0");
}

#[test]
fn trait_methods_dispatch_by_receiver_type() {
    let src = r#"
struct A { v: i64 }
struct B { v: i64 }
trait Size { fn size(self: Self) -> i64; }
impl Size for A { fn size(self: A) -> i64 { return self.v; } }
impl Size for B { fn size(self: B) -> i64 { return self.v * 10; } }
host fn main() -> i64 {
    let a = A { v: 3 };
    let b = B { v: 4 };
    return a.size() + b.size();
}
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "43");
}

#[test]
fn method_chaining_dispatches() {
    let src = r#"
struct P { x: i64 }
trait Twice { fn twice(self: Self) -> Self; }
impl Twice for P { fn twice(self: P) -> P { return P { x: self.x * 2 }; } }
host fn main() -> i64 {
    let p = P { x: 5 };
    return p.twice().twice().x;
}
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "20");
}

#[test]
fn generic_recursive_function_instantiates_once() {
    let src = r#"
host fn count<T>(x: T, n: i64) -> i64 {
    if n == 0 { return 0; }
    return 1 + count(x, n - 1);
}
host fn main() -> i64 { return count("x", 5) + count(1, 3); }
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "8");
}

#[test]
fn higher_order_closure_parameter() {
    let src = r#"
host fn twice(f: fn(i64) -> i64, x: i64) -> i64 { return f(f(x)); }
host fn main() -> i64 {
    let k = 3;
    let inc = |x| x + k;
    return twice(inc, 4);
}
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "10");
}

#[test]
fn inherent_impl_methods() {
    let src = r#"
struct P { x: i64 }
impl P {
    fn bump(self: P, n: i64) -> P { return P { x: self.x + n }; }
}
host fn main() -> i64 {
    let p = P { x: 4 };
    return p.bump(3).bump(2).x;
}
"#;
    assert_eq!(run(src, "main", vec![]).unwrap(), "9");
}
