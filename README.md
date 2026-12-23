# coyote

A programming language for the Apple Neural Engine.

`.cy` source compiles directly to the HWX Mach-O binaries the ANE driver
loads. No CoreML, no `.mlpackage`, no Python, no Apple codegen anywhere in
the pipeline. The model isn't data read by a framework — it's a compiled
program running on silicon you own.

```coyote
param wg:  frozen f16[1024, 3072] @ "models/qwen3-0.6b/model.safetensors::model.layers.0.mlp.gate_proj.weight"
param wu:  frozen f16[1024, 3072] @ "models/qwen3-0.6b/model.safetensors::model.layers.0.mlp.up_proj.weight"
param wd:  frozen f16[3072, 1024] @ "models/qwen3-0.6b/model.safetensors::model.layers.0.mlp.down_proj.weight"
param g0:  frozen f16[1024]       @ "models/qwen3-0.6b/model.safetensors::model.layers.0.input_layernorm.weight"

io x: in f16[1024]
io y: out f16[1024]

fn main(x: f16[1024]) -> f16[1024] {
    let h = rmsnorm(x, g0);
    x + (silu(h @ wg) * (h @ wu)) @ wd
}
```

That's a real Qwen3-0.6B MLP block — the actual checkpoint tensors —
compiled to ANE programs and verified on-chip against the CPU evaluator
at fp16 noise (`max |ane − cpu| = 0.001`).

## what it does today

- **`grad` is a keyword.** `w -= 0.1 * grad(loss(x, t, w1, w2), w1)`
  lowers to forward + backward + an in-place packed weight update on the
  chip. Training is a language primitive, not a framework call.
- **`state` blocks** are persistent on-chip tensors — KV caches that
  scatter-write a row per step and attend over accumulated history.
- **`@ "file.safetensors::tensor"`** loads real weights (BF16/F16/F32),
  with `[r0:r1,c0:c1]` range slices for head-split projections.
- **Shapes are types.** `f16[64, 64] @ f16[128]` fails at compile time
  with a source location, not a runtime crash.
- **`sealed` values cannot reach an io boundary** — the compiler rejects
  the program. Privacy is a compile error, not a policy.
- Every artifact is born with a manifest: source hash, MIL hash,
  invariants, capabilities, weight provenance.

## the organism stratum

Coyote is two languages that share a type system. `fn` bodies compile to
ANE programs; `host fn` bodies run in a bytecode VM that treats compiled
programs as first-class values:

```coyote
fn layer(x: f16[1024], pos: f16[64], mask: f16[64],
         cos: f16[64], sin: f16[64]) -> f16[2048] { /* GQA + SwiGLU */ }

table emb: f16[151936, 1024] @ "model.safetensors::model.embed_tokens.weight"

host fn main() -> i64 {
    var tok = 151643;                 // BOS
    var x = emb[tok];                 // row gather — host data, never silicon
    var step = 0;
    while step < 8 {
        let lg = layer(x, onehot(step % 64, 64), causal(step % 64, 64),
                       rope_cos(step, 64), rope_sin(step, 64));
        tok = argmax(lg);             // argmax on the host, like Apple's sampler
        witness("tok", tok);          // hash-chained log — the organism's ledger
        x = emb[tok];
        step += 1;
    }
    return tok;
}
```

- **Programs are values.** `let f = layer; f(x, ...)` dispatches to
  silicon (or `--cpu` reference). A program's type is its io signature —
  a shape mismatch across the CPU↔ANE boundary is a compile error.
- **Host types**: `i64 f64 bool str token dfa [T] {K: V} struct enum`,
  control flow `if/else match while for break continue return`,
  `import "file.cy"`, `% && || !`.
- **Constitutional pass at compile time:**
  - **Transitive `cap` checking:** capabilities (`fs`, `patch`, `erase`,
    `cortex`, `net`, ...) propagate across the call graph; using an
    undeclared capability is a compile error (`no cap::X → no X`).
  - **Determinism (`det` / `stoch`):** `host det fn` and `reflex` bodies
    reject any direct or transitive call to stochastic ops (`rand`, `cortex_ask`).
  - **Audited reflexes (`reflex` / `axon`):** `reflex name(...) -> Reflex`
    is statically forced to be `det`, zero-capability, and non-steering
    (reflexes brake, never steer); every non-`Pass` firing (`Alert`,
    `Brake`, `Quarantine`) is automatically hash-chained into `witness.jsonl`.
- **Sovereign organ primitives built into the language:**
  - `dfa_compile` / `dfa_scan` — streaming Aho-Corasick firewall (`macuahuitl`).
  - `quorum` — council deliberation with structurally preserved minority dissent (`tokala`).
  - `propose_patch` — bounded-autonomy marshal with protected-surface & blast-radius caps (`akicita`/`xipe`, requires `cap patch`).
  - `erase` — certified erasure with verified decryption failure (`camazotz`, requires `cap erase`).
  - `read_file` / `write_file` (`cap fs`) and `cortex_ask` (`cap cortex`, SLICKS bridge).
- **`table`** declares host-side data (embedding tables, corpora) — it is
  unnameable inside `fn`, so a 600MB lookup table can never become an ANE
  weight blob.
- **`self_token()`** returns the organism's witnessed identity `{id, epoch}` —
  `id` binds to the build manifest, `epoch` advances with the witness chain.
- **`witness(tag, val)`** appends to a hash-chained log — every token,
  every decision, tamper-evident by construction.
- **`migrate(path)`** freezes the whole organism mid-thought — stack,
  frames, tensors, maps, enums, DFAs, witness chain — into a snapshot.
  `--resume` refuses a body that isn't this organism's own (lineage check
  on the manifest hash) and continues the chain where it froze, even across
  ANE ↔ `--cpu` backends.
- **`die()`** halts with attestation.

The split is deliberate: `cap`/`sealed`/`det`/`reflex`/`invariant` are
compile-time — the constitution is enforced before silicon ever runs.
`die`/`migrate`/`witness` are runtime — identity is produced by living.

## receipts

`examples/qwen28.cy` — a **full 28-layer Qwen3-0.6B decode** driven
entirely from `.cy` source: 29 compiled ANE programs (17,780 program
nodes across `l0`..`l27` + `head`), 2,942 real safetensors weight slices,
28 independent instanced KV caches (`l0.kv`..`l27.kv`) from one `state kv`
spec, surface pooling across ~143k dispatches, every generated token
hash-chained into `witness.jsonl`.

`examples/sovereign.cy` (+ `examples/organs.cy`) — the full sovereign
anatomy in one `.cy` program: `import`, `enum`/`match`, `{K: V}` maps,
`reflex` arc (`axon`), `dfa_compile`/`dfa_scan` (`macuahuitl`),
dissenting `quorum` (`tokala`), `propose_patch` (`akicita`/`xipe`),
certified `erase` (`camazotz`), `cap`-gated file I/O + `cortex_ask`,
and ANE/`--cpu` execution.

`examples/qwenlayer.cy` — a full Qwen3-0.6B decoder layer: 16 GQA
attention heads, RoPE, KV cache (`state`), SwiGLU MLP, residuals. All
105 weights sliced from the real safetensors checkpoint. 635 native ANE
programs, KV accumulating across steps:

```
step   0  |ane−cpu| pred 0.002856  kv 0.179768  |kv| 2309.049
step   3  |ane−cpu| pred 0.002617  kv 0.179768  |kv| 9236.196
✓ 4 steps — weights live on-chip, fed back each step
```

`examples/train.cy` — on-chip training via `grad` (MSE 1.35 → 0.12 over
20 steps, weights fed back each step). `examples/adam_m3b.cy` — on-chip
backprop through `rmsnorm`, `relu`, `gelu`, and `softmax` with `adam`
moment updates. `examples/m2_ops.cy` and `examples/batched_m2.cy` —
batched matmul (`M > 1`), `q4` weights, `gelu`, `concat`, slices
`h[0..32]`, `w[row]` gather, standalone `.T`, and `tensor / tensor`
division verified on silicon against CPU. `examples/decode.cy` — KV-cache
decode step. `examples/ffn.cy` — first light.

`examples/head_to_head.rs` (`cargo run --release --example head_to_head`) —
live hardware benchmark comparing Coyote (`.cy`) against raw Rust across
tool/reflex compile turnaround (`0.07 ms` vs `162 ms`, `1.5 KB` `.wasm` vs
`458 KB` Mach-O), Qwen3-0.6B MLP ANE step latency (`6.8–7.1 ms` vs `14.8–20.7 ms`
CPU), 20-step on-chip ANE `grad` training (`19 LOC` vs `~260 LOC`), and
the full sovereign organ pipeline (`63 µs` in-memory VM vs `819–1,541 µs`
JSON sidecar I/O).

`examples/qwenorg.cy` — single-layer Qwen3 organism decode loop.
`examples/organism.cy` — structs, vectors, loops, recursion, and a
program passed by value without needing a checkpoint.

`examples/finetune.cy` — on-chip adapter fine-tuning: a frozen base
weight plus a factorized residual adapter (`x @ w + relu(x @ a) @ b`),
`adam` updates in the same binary, MSE 2.54 → 0.17 over 12 steps.

`examples/lora8.cy` — true rank-8 LoRA on silicon via a masked
bottleneck: `((x @ la) * sel) @ lb` zeroes coordinates ≥ 8 and gives
the dead weights exactly zero gradient. `coyote-apple genmask sel:8:64`
generates the selector; MSE 0.78 → 0.53 over 12 steps with only
la[:, 0:8] and lb[0:8, :] moving.

## build + run

```sh
cargo build
cargo test          # soundness diags, host-vm eval, repl parsing, corpus gate
./target/debug/coyote check  examples/sovereign.cy    # parse + shape + constitutional check
./target/debug/coyote run    examples/sovereign.cy -o out/sovereign
./target/debug/coyote run    examples/sovereign.cy -o out/sovereign --cpu
./target/debug/coyote run    examples/train.cy -o out/train --steps 20
./target/debug/coyote run    examples/finetune.cy -o out/finetune --steps 12
./target/debug/coyote run    examples/qwen28.cy -o out/qwen28
./target/debug/coyote repl   examples/organism.cy --cpu   # interactive shell
```

`coyote-apple` (sibling repo at `../coyote-apple`, path-dep on this
crate) is the org profile: every verb above passes through unchanged, plus
`spec`/`audit`/`package`/`verify`/`unpack`/`bench`/`oracle`/`genmask`/`diff`
for capability matrices, hash-chained build provenance, `.cypack`
distributables, pipeline/organism-exec timing, semantic parity gating,
rank-selector mask generation, and build deltas. See
`coyote-apple/APPLE.md`.

`coyote repl [file.cy]` loads the organism once, then gives a prompt:
`name(args)` calls host fns on the live VM, bare expressions evaluate,
`host fn`/`struct`/`param` declarations extend the session, and
`:fns`/`:progs`/`:params`/`:main`/`:step`/`:w`/`:load` introspect and
drive it (`:help` for the rest).

The qwen examples want a real checkpoint at `models/qwen3-0.6b/` —
download `Qwen/Qwen3-0.6B` `model.safetensors` (BF16) from Hugging Face.

## the language

`param`/`io`/`state`/`invariant`/`cap`/`provenance`/`table`/`struct`
decls, generic-dim fns (`fn ffn<D,F>(x: f16[D]) -> f16[F]`), `@`/`.T`,
`let`/`var`/`op=`, builtins `relu sigmoid tanh silu softmax rmsnorm mse
outer`, `grad` reverse-mode AD, `trainable`/`frozen`/`sealed` qualifiers.
`host fn` bodies: full control flow, structs, vectors, payload enums,
rich `match` patterns (literals, ranges, bindings, or-alternatives, nested
struct patterns, variants), generic host functions (`host fn id<T>(x: T) -> T`)
with explicit type-parameter metadata, first-class closures (`|x| x + k`,
including immediate calls and value captures), trait/inherent methods on
structs, enums, composites, and primitives (`impl Trait for Type` +
`value.method(args)`), runtime tensor comparisons/conditionals/loops on the
CPU evaluator (and comparisons/select on the ANE), and first-class program
values. Host natives include `argmax onehot causal
rope_cos rope_sin zeros self_token witness die migrate rand`. See
[SPEC.md](SPEC.md) for the grammar and semantics, [CHARTER.md](CHARTER.md)
for where it's going.

Requires: Apple Silicon, macOS with the ANE. MIT.
