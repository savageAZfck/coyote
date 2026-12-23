//! coyote AST — the parsed surface language.

#[derive(Debug, Clone)]
pub struct Sp<T> {
    pub v: T,
    pub line: usize,
    pub col: usize,
}

/// Structural equality ignores source spans so a canonical formatter can
/// assert that re-parsing its output produced the same AST.
impl<T: PartialEq> PartialEq for Sp<T> {
    fn eq(&self, other: &Self) -> bool {
        self.v == other.v
    }
}

pub fn sp<T>(v: T, line: usize, col: usize) -> Sp<T> {
    Sp { v, line, col }
}

/// A dimension: literal or generic name bound at instantiation.
#[derive(Debug, Clone, PartialEq)]
pub enum Dim {
    Lit(i64),
    Name(String),
}

/// Element dtypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DType {
    F16,
    F32,
    I32,
    I64,
    Q4,
}

impl DType {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "f16" => Self::F16,
            "f32" => Self::F32,
            "i32" => Self::I32,
            "i64" => Self::I64,
            "q4" => Self::Q4,
            _ => return None,
        })
    }
    pub fn mil(self) -> &'static str {
        match self {
            Self::F16 => "fp16",
            Self::F32 => "fp32",
            Self::I32 => "int32",
            Self::I64 => "int64",
            Self::Q4 => "int8",
        }
    }
}

/// A type: `dtype[dims]` tensor, or bare `dtype` scalar.
/// `dt_var` is set when the dtype position holds a generic name —
/// `fn f<D>(x: D[64])` — bound to a concrete dtype at each callsite
/// the same way `Dim::Name` binds generic dims.
#[derive(Debug, Clone, PartialEq)]
pub struct Ty {
    pub dt: DType,
    pub dt_var: Option<String>,
    pub dims: Vec<Dim>,
}

impl Ty {
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }
}

/// Host-stratum types — the organism layer. Tensor types ride through
/// as opaque handles; everything else is CPU data.
#[derive(Debug, Clone, PartialEq)]
pub enum HTy {
    I64,
    U32,
    U64,
    I128,
    U128,
    F64,
    Bool,
    Str,
    Unit,
    /// `token` — witnessed organism identity (id + epoch).
    Token,
    /// `dfa` — compiled Aho-Corasick state machine (`macuahuitl`/`mil_machines`).
    Dfa,
    /// `f16[N, M]` — a handle into the tensor store.
    Tensor(Ty),
    /// `[T]` — a growable vec.
    Vec(Box<HTy>),
    /// `{K: V}` — an insertion-ordered map (`K` is `str` or `i64`).
    Map(Box<HTy>, Box<HTy>),
    /// a declared `struct` or `enum` type.
    Struct(String),
    /// `ane(t1, t2) -> r` — a first-class compiled program value.
    AneFn(Vec<HTy>, Box<HTy>),
    /// `peer` — a treaty-bound handle to another organism. Opaque,
    /// unordered, non-arithmetic; created by extern, checked by treaty.
    Peer,
    /// Linear move-only single qubit.
    Qubit,
    /// Linear move-only fixed-width qubit register.
    QReg(usize),
    /// `det T` — determinism-qualified param type: a value with `stoch`
    /// provenance may not enter a `det` param. Transparent for type
    /// identity — the qualifier is a flow contract, not a new type.
    Det(Box<HTy>),
}

impl HTy {
    /// Scalar bit width for fixed-width integer host types.
    pub fn int_bits(&self) -> Option<usize> {
        match self {
            HTy::U32 => Some(32),
            HTy::I64 | HTy::U64 => Some(64),
            HTy::I128 | HTy::U128 => Some(128),
            _ => None,
        }
    }
    pub fn is_int_scalar(&self) -> bool {
        self.int_bits().is_some()
    }
}

/// Declared determinism mode on a host function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetMode {
    /// Unannotated — inferred from call graph (`det` unless calling `stoch`).
    Auto,
    /// Explicitly `det` — calling a `stoch` fn or native is a compile error.
    Det,
    /// Explicitly `stoch` — non-deterministic / sampling allowed.
    Stoch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qual {
    Frozen,
    Trainable,
    /// `sealed` — cannot cross the io boundary; enforced at lower time.
    Sealed,
    Plain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoDir {
    In,
    Out,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Decl {
    /// `import "other.cy"` — splice another coyote module's declarations.
    /// `import "other.cy" as m` — splice under namespace `m`: the
    /// module's top-level names become `m::name`, and bare references
    /// inside it that resolve to its own decls are renamed to match.
    Import {
        path: Sp<String>,
        alias: Option<Sp<String>>,
    },
    /// `invariant name` — constitutional clause, name recorded into artifact.
    Invariant(Sp<String>),
    /// `cap hear, see, net::send` — declared capabilities.
    Cap(Vec<Sp<String>>),
    /// `provenance { k: "v" ... }` — signed into the artifact.
    Provenance(Vec<(Sp<String>, Sp<String>)>),
    /// `param w: frozen f16[K, N]` — weight tensor, const or trainable.
    /// Optional `@ "file.safetensors::tensor"` source — without it the
    /// param inits deterministically from its name.
    Param {
        name: Sp<String>,
        qual: Qual,
        ty: Sp<Ty>,
        src: Option<Sp<String>>,
        /// `lineage <key>` — cite a key from the program's `provenance`
        /// block; checked at compile time so a weight can only carry
        /// lineage the program itself attests.
        lineage: Option<Sp<String>>,
    },
    /// `io x: in f16[K]` / `io y: out f16[N]` — function boundary.
    Io {
        name: Sp<String>,
        dir: IoDir,
        ty: Sp<Ty>,
    },
    /// `state kv { k: f16[L, C, D], len: i32 }` — persistent state block.
    State {
        name: Sp<String>,
        fields: Vec<(Sp<String>, Sp<Ty>)>,
    },
    /// `table embed: f16[V, N] @ "file::tensor"` — a host-stratum data
    /// source: readable, indexable, never lowered to silicon.
    Table {
        name: Sp<String>,
        ty: Sp<Ty>,
        src: Option<Sp<String>>,
    },
    /// `struct Point { x: f64, y: f64 }` — host-stratum data.
    Struct {
        name: Sp<String>,
        fields: Vec<(Sp<String>, Sp<HTy>)>,
    },
    /// `enum Decision { Permit, Hold(str), Deny(str) }` — sum type.
    Enum {
        name: Sp<String>,
        variants: Vec<(Sp<String>, Vec<Sp<HTy>>)>,
    },
    /// `extern [det|stoch] fn name(args...) [-> ret] [cap c1, c2];` —
    /// host/FFI function bound from Rust or Swift, checked under the
    /// same constitutional rules as native functions.
    ExternFn(Sp<ExternFn>),
    /// `treaty Name { allow a, b; deny c, d; }` — the terms a peer
    /// connection is negotiated under. Compiled into the build; a
    /// treaty name is the handle `peer_connect` binds at runtime.
    Treaty {
        name: Sp<String>,
        allow: Vec<Sp<String>>,
        deny: Vec<Sp<String>>,
    },
    Fn(Sp<Fn>),
    HostFn(Sp<HFn>),
    /// `trait Name { fn sig(...); }` — a real AST declaration, not just
    /// parser-local metadata. `impl` declarations reference these names.
    Trait(TraitDecl),
    /// `[trait] impl Trait for Type { ... }` — keeps both the trait
    /// relationship and the parsed method definitions in the AST.
    Impl(ImplDecl),
    /// Generic host function template with explicit type parameters.
    /// Monomorphized on demand by `hostck`; no synthetic capabilities.
    GenericHostFn {
        func: Sp<HFn>,
        typarams: Vec<Sp<String>>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct TraitMethodSig {
    pub name: Sp<String>,
    pub args: Vec<(Sp<String>, Sp<HTy>)>,
    pub ret: Option<Sp<HTy>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TraitDecl {
    pub name: Sp<String>,
    pub methods: Vec<TraitMethodSig>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ImplDecl {
    pub trait_name: Option<Sp<String>>,
    pub ty: Sp<HTy>,
    pub methods: Vec<Sp<HFn>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExternFn {
    pub name: String,
    pub args: Vec<(Sp<String>, Sp<HTy>)>,
    pub ret: Option<Sp<HTy>>,
    pub det: DetMode,
    pub caps: Vec<Sp<String>>,
}

/// Which compute stratum a tensor `fn` lowers to: `fn` targets the
/// neural engine, `gpu fn` declares a GPU-stratum program. Non-Ane
/// targets resolve through `backend::register_backend` — the language
/// carries the tag, a distribution provides the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Target {
    Ane,
    Gpu,
    Enc,
    /// reversible stratum — `rev fn` programs are bijective by
    /// construction; every one carries a compiler-derived,
    /// oracle-verified inverse (`uncall` runs it backwards).
    Rev,
}

impl Target {
    pub fn name(self) -> &'static str {
        match self {
            Target::Ane => "ane",
            Target::Gpu => "gpu",
            Target::Enc => "enc",
            Target::Rev => "rev",
        }
    }
}

/// Where a tensor `fn` executes: `Local` on this machine's silicon,
/// `Mesh` across treaty-verified peers on the federation wire,
/// `Pcc` inside an attested remote enclave. The site is orthogonal
/// to the compute stratum — `pcc enc fn` runs the ciphertext engine
/// on attested remote hardware, `mesh fn` runs ANE math on a peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Site {
    Local,
    Mesh,
    Pcc,
}

impl Site {
    pub fn name(self) -> &'static str {
        match self {
            Site::Local => "local",
            Site::Mesh => "mesh",
            Site::Pcc => "pcc",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fn {
    pub name: String,
    /// compute stratum — `fn` is Ane, `gpu fn` is Gpu.
    pub target: Target,
    /// execution site — bare `fn` is Local, `mesh fn`/`pcc fn` dispatch.
    pub site: Site,
    /// generic dim names, e.g. `<M, K, N>`
    pub dims: Vec<Sp<String>>,
    pub args: Vec<(Sp<String>, Sp<Ty>)>,
    pub ret: Option<Sp<Ty>>,
    /// `inv name` clause — the declared inverse for `rev fn`s whose
    /// inverse can't be fully auto-derived. Verified by oracle:
    /// `inv∘f = id` must hold on the domain.
    pub inv: Option<Sp<String>>,
    pub body: Vec<Sp<Stmt>>,
}

/// A host-stratum function — bytecode-compiled, runs on the CPU,
/// calls ANE programs as first-class values. Also represents `reflex`
/// declarations (`is_reflex = true`), which the constitutional checker
/// forces to be `det`, capability-free, and returning `Reflex`.
#[derive(Debug, Clone, PartialEq)]
pub struct HFn {
    pub name: String,
    /// `rev host fn` — bijective host function; revck enforces the
    /// reversible subset and rev_lower derives `{name}_inv`.
    pub rev: bool,
    pub args: Vec<(Sp<String>, Sp<HTy>)>,
    pub ret: Option<Sp<HTy>>,
    pub det: DetMode,
    /// Optional explicit capability bound `cap a, b` on this fn.
    pub caps: Option<Vec<Sp<String>>>,
    pub is_reflex: bool,
    pub body: Vec<Sp<Stmt>>,
}

/// A pattern in a `match` arm: literal, enum variant, `_`, or `|` alternatives.
#[derive(Debug, Clone, PartialEq)]
pub enum Pat {
    Wildcard(usize, usize),
    /// A lower-case identifier binds the scrutinee (or a field value).
    Binding(Sp<String>),
    LitInt(i64),
    LitBool(bool),
    LitStr(String),
    /// Integer range: `lo..hi` (half-open) or `lo..=hi` (inclusive).
    Range {
        lo: Option<i64>,
        hi: Option<i64>,
        inclusive: bool,
    },
    Variant {
        name: Sp<String>,
        binds: Vec<Sp<String>>,
    },
    /// Struct destructuring with nested patterns: `Point { x: 1, y }`.
    Struct {
        name: Sp<String>,
        fields: Vec<(Sp<String>, Pat)>,
    },
    Or(Vec<Pat>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Let {
        name: Sp<String>,
        /// host-stratum annotation (None on the tensor stratum)
        hty: Option<Sp<HTy>>,
        ty: Option<Sp<Ty>>,
        mutable: bool,
        expr: Sp<Expr>,
    },
    Assign {
        name: Sp<String>,
        op: AssignOp,
        expr: Sp<Expr>,
    },
    /// assignment to a postfix target — `kv.k = e` or `kv.k[pos] = e`.
    Store {
        target: Sp<Expr>,
        op: AssignOp,
        expr: Sp<Expr>,
    },
    /// host stratum: `if c { } else { }`
    If {
        cond: Sp<Expr>,
        then: Vec<Sp<Stmt>>,
        els: Vec<Sp<Stmt>>,
    },
    /// reversible stratum: `if test { S } else { T } fi assert` —
    /// dual-branch conditional (Janus semantics). `test` must hold on
    /// entry to the taken branch; `assertion` must hold on exit.
    /// Inversion swaps their roles.
    RevIf {
        test: Sp<Expr>,
        assertion: Sp<Expr>,
        then: Vec<Sp<Stmt>>,
        els: Vec<Sp<Stmt>>,
    },
    /// reversible stratum: `x <=> y` — exchange two values.
    /// Trivially self-inverse.
    Swap {
        left: Sp<Expr>,
        right: Sp<Expr>,
    },
    /// reversible stratum: `uncall f(args)` — execute the
    /// compiler-derived inverse of `f` (Janus `uncall`).
    Uncall {
        name: Sp<String>,
        args: Vec<Sp<Expr>>,
    },
    /// host stratum: `match e { Pat => { ... } }`
    Match {
        expr: Sp<Expr>,
        arms: Vec<(Pat, Vec<Sp<Stmt>>)>,
    },
    /// host stratum: `while c { }`
    While {
        cond: Sp<Expr>,
        body: Vec<Sp<Stmt>>,
    },
    /// host stratum: `for i in lo..hi { }`
    For {
        var: Sp<String>,
        lo: Sp<Expr>,
        hi: Sp<Expr>,
        body: Vec<Sp<Stmt>>,
    },
    Break,
    Continue,
    /// `return e;` — real control flow on the host stratum. On the
    /// tensor stratum it desugars to the `__ret` marker call.
    Return(Option<Sp<Expr>>),
    Expr(Sp<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
    /// `^=` — xor-assign. Self-inverse; the reversible update
    /// primitive (Janus `!=`).
    Xor,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Lit(f64),
    Int(i64),
    Bool(bool),
    Str(String),
    /// `[a, b, c]` — vec literal (host stratum).
    VecLit(Vec<Sp<Expr>>),
    /// `{k: v, ...}` — map literal (host stratum).
    MapLit(Vec<(Sp<Expr>, Sp<Expr>)>),
    /// `Name { f: e, ... }` — struct literal (host stratum).
    StructLit(Sp<String>, Vec<(Sp<String>, Sp<Expr>)>),
    Ident(String),
    Unary(UnOp, Box<Sp<Expr>>),
    Bin(BinOp, Box<Sp<Expr>>, Box<Sp<Expr>>),
    /// `x.T`
    Transpose(Box<Sp<Expr>>),
    /// `f(a, b, dim = last)` — named args allowed.
    Call(String, Vec<Sp<Expr>>, Vec<(Sp<String>, Sp<Expr>)>),
    /// `uncall f(args)` — expression-position inverse call (Janus).
    /// Host stratum: resolves `f`'s declared `inv` name or derived
    /// `{f}_inv` and dispatches that program. Pure — same value
    /// discipline as `Call`.
    Uncall(String, Vec<Sp<Expr>>),
    /// `x[i]` / `x[a..b]` — index/slice (v1: literal or generic indices only).
    Index(Box<Sp<Expr>>, Vec<Sp<Index>>),
    /// `s.field` — struct/state field access.
    Field(Box<Sp<Expr>>, Sp<String>),
    /// `e?` — try/propagate: on a `Result`-style enum (`Ok`/`Err`)
    /// unwraps the Ok payload or returns the Err early. Only valid in
    /// `let`/`var`/`assign` position on the host stratum.
    Try(Box<Sp<Expr>>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Index {
    Expr(Sp<Expr>),
    Range(Option<Box<Sp<Expr>>>, Option<Box<Sp<Expr>>>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    MatMul,
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub decls: Vec<Decl>,
}
