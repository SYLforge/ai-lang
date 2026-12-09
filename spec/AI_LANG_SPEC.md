# AI-Lang Formal Language Specification v3 (`Spec v3`)

AI-Lang Spec v3 defines a machine-native, deterministic, statically verifiable discrete–symbolic reasoning and inter-agent communication protocol. Every structured field uses 1-byte printable ASCII (`0x20..0x7E`) with LF (`\n`) line endings and a single-byte pipe delimiter (`|`) to enforce tokenizer-normalization hygiene and zero-ambiguity parsing across heterogeneous LLM tokenizers.

---

## 1. Packet Anatomy

A canonical AI-Lang Spec v3 packet consists of a 1-line Speech-Act Envelope Header followed by four ordered blocks:

```text
@PROPOSE|MAX=12
<Z>step plan in compact free-form tokens</Z>
<REG>
r0|G|SET|apples=6|6
r1|G|SET|price=3|3
r2|D|MUL|r0,r1|18
</REG>
<CHK>PASS|r2/r1==r0</CHK>
<ANS>18</ANS>
```

### Block Constraints Summary
| Section | Syntax Constraint | Reasoning Mode |
| :--- | :--- | :--- |
| Line 1: Header | `+FC / +VC` (Speech-act + `MAX=N`) | Deterministic routing & overthink budget |
| `<Z>...</Z>` | Free-form single-line latent/shorthand plan (`No </Z>`) | Unconstrained planning / Macro-Ops |
| `<REG>...</REG>` | `+FC / +VC` (Strict SSA DAG, 5 pipe fields per line) | Deterministic verifiable execution trace |
| `<CHK>...</CHK>` | `+FC / +VC` (`PASS|<expr>` or `FAIL@r<K>|<expr>`) | Backward parity & ECC syndrome |
| `<ANS>...</ANS>` | `+VC` (Canonical answer string) | Extracted final output |

---

## 2. Speech-Act Envelope & Budget Firewall (Line 1)

Header grammar:
- `@PROPOSE|MAX=<N>` — Agent 1 initial structured proposal.
- `@AUDIT|MAX=<N>` — Contrastive verification / arbitration turn.
- `@REPAIR@r<K>|MAX=<N>` — Truncate-and-Repair handoff truncated immediately before register `r<K>`.
- `@COMMIT|MAX=<N>` — Verified final commit after `<CHK>PASS`.

Budget & Hygiene rules:
1. `<N>` MUST be an integer in `[1, 32]`.
2. Let `M` be the number of lines inside `<REG>`. A packet violates the **Overthink Firewall** iff `M == 0` or `M > N` or `M > 32`.
3. Zero optional whitespace is permitted adjacent to `|` or `,` inside Line 1, `<REG>`, or `<CHK>`, preventing subword BPE boundary shifts (`"| "` vs `"|"`) across distinct model tokenizers.
4. Carriage returns (`\r`), non-ASCII Unicode confusables (`−`, `×`, `÷`, NBSP `\u00A0`, zero-width `\u200B`), and prompt-injection control strings (`ignore previous`, `<|im_start|>`, `<|im_end|>`, `system:`, `assistant:`, `user:`) inside structured fields are unconditionally rejected.

---

## 3. Strict SSA DAG (`<REG>`)

Each line inside `<REG> ... </REG>` MUST follow:

```text
r<idx>|<EVID>|<OP>|<ARGS>|<VAL>
```

### 3.1 SSA & Acyclicity Invariants
1. **Sequential Single Assignment:** Line `i` (0-indexed) MUST define register `r{i}` (`r0`, `r1`, ..., `r{m-1}`). Skipping indices or re-assigning any existing register `r<j>` (`j <= i`) is illegal.
2. **Acyclic Dependencies (DAG):** Every register token `r<k>` referenced in `<ARGS>` MUST satisfy `0 <= k < i`. Self-references (`r{i}`) and forward references (`k > i`) are illegal.

### 3.2 Mandatory 1-Token Evidentiality Tag (`<EVID>`)
Every register MUST carry one of three epistemic provenance tags:
- **`G` (Given):** Exact quantity, symbol, equation, or entity relation stated in the source prompt (`SET`, `EQ`, `STATE`).
- **`D` (Derived):** Deterministically computed from prior `G`/`D` registers and verified via SymPy. **Taint rule:** A `D` register MUST NOT depend on any `H`-tagged or invalid ancestor register, and its `<VAL>` MUST mathematically match `<OP>(<ARGS>)`.
- **`H` (Hypothesis):** Unverified assumption, heuristic simplification, or intermediate symbolic step not yet SymPy-verified.

### 3.3 Unambiguous Operator Whitelist (`<OP>`)
| `<OP>` | Expected `<ARGS>` Form | Semantics |
| :--- | :--- | :--- |
| `SET` | `<label>=<num_or_expr>` or `<num_or_expr>` | Bind premise/literal value |
| `ADD` | `a,b[,c...]` | Sum `a + b + ...` |
| `SUB` | `a,b` | Difference `a - b` |
| `MUL` | `a,b[,c...]` | Product `a * b * ...` |
| `DIV` | `a,b` | Quotient `a / b` (`b != 0`) |
| `POW` | `a,b` | Power `a ** b` |
| `MOD` | `a,b` | Modulo `a % b` |
| `SUM` | `a,b[,...]` | Summation of list |
| `PROD` | `a,b[,...]` | Product of list |
| `MIN` | `a,b[,...]` | Minimum |
| `MAX` | `a,b[,...]` | Maximum |
| `PCT` | `part,pct` | Percentage value `part * pct / 100` |
| `RATIO` | `a,b` | Ratio `a / b` |
| `EQ` | `lhs=rhs` | Equation constraint |
| `SOLVE` | `expr_or_eq,var` or `r_eq,var` | Solve equation for variable `var` |
| `EXPR` | `<arithmetic_expr>` | Arbitrary multi-op SymPy expression over prior registers |
| `STATE` | `<entity>=<state>` | Deterministic state-tracking transition |

---

## 4. Backward Verification (`<CHK>`) & Exact Truncate-and-Repair

- `<CHK>` MUST emit either:
  - `<CHK>PASS|<check_expr></CHK>` — Backward substitution or conservation check satisfied (`syndrome == 0`).
  - `<CHK>FAIL@r<K>|<check_expr></CHK>` — Error localized at register `r<K>` (`syndrome != 0`).
- **Exact Truncation Rule (`@REPAIR@r<K>`):** When `FAIL@r<K>`, a SymPy `D`-violation, an `H`-register fault, or `0-ms HSRM` flags a trace, identify `K = earliest_fault_reg` (or `earliest_h_reg`, falling back to `0` if none):
  1. Emit header `@REPAIR@r{K}|MAX=<N>`.
  2. Retain ONLY `<Z>...</Z>` (optional stripped summary) and verified prefix registers `r0..r{K-1}` inside `<REG>`.
  3. **Strictly withhold** all registers `r{K}..r{m-1}` and candidate `<ANS>` so downstream repair models receive zero poisoned conclusions.
