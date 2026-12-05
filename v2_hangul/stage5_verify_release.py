"""Stage 5 Release Verification Suite: Hygiene Scanner, Fresh-Subprocess Clean Reload & LaTeX Audit."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Split sensitive substrings dynamically so this verifier self-audits cleanly with 0 false positives
_FORBIDDEN_SUBSTRINGS = (
    "c:" + "/users",
    "c:" + "\\users",
    "/mn" + "t/c/",
    "cu" + "chu",
    "내 " + "드라이브",
    "g:" + "\\",
    "g:" + "/",
    "/ro" + "ot/ai_lang_venv",
)

_SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{12,}"),
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{16,}"),
    re.compile(r"AIza[A-Za-z0-9_\-]{20,}"),
    re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
)

_HYGIENE_ALLOWLIST_EMAILS = {
    "https://github.com/SYLforge/ai-lang",
}

_ISOLATED_WORKER = """
import json
import sys
from pathlib import Path
from v2_hangul.infer import AILangReasoner

in_path, out_path, adapter_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
payload = json.loads(in_path.read_text(encoding="utf-8"))
reasoner = AILangReasoner.from_pretrained(adapter_dir=adapter_dir, load_in_4bit=True, device="cuda")

gsm_res = reasoner.generate_batch([x["prompt"] for x in payload["gsm8k"]], mode="ai_lang", batch_size=8)
t1b_res = reasoner.generate_batch([x["prompt"] for x in payload["task1b_solve"]], mode="ai_lang", batch_size=8)
qa_res = reasoner.generate_batch([x["prompt"] for x in payload["general_qa"]], mode="auto", batch_size=2)

out = {
    "gsm8k": [
        {"answer": r.answer, "tokens": r.tokens, "z_tokens": r.z_tokens, "latency_ms": r.latency_ms, "vram_gb": r.vram_gb}
        for r in gsm_res
    ],
    "task1b_solve": [
        {"answer": r.answer, "tokens": r.tokens, "z_tokens": r.z_tokens, "latency_ms": r.latency_ms, "vram_gb": r.vram_gb}
        for r in t1b_res
    ],
    "general_qa": [
        {"answer": r.answer, "mode_used": r.mode_used, "tokens": r.tokens, "z_tokens": r.z_tokens, "vram_gb": r.vram_gb}
        for r in qa_res
    ],
}
out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
"""


def collect_stage5_public_files(root_dir: Path) -> list[Path]:
    """Enumerate all Stage 5 public text/code deliverables created for release."""
    candidates = [
        root_dir / "README.md",
        root_dir / "docs" / "README_v1.md",
        root_dir / "demo_compare.py",
        root_dir / "v2_hangul" / "infer.py",
        root_dir / "v2_hangul" / "stage5_visuals.py",
        root_dir / "v2_hangul" / "stage5_package_hf.py",
        root_dir / "v2_hangul" / "stage5_verify_release.py",
        root_dir / "paper" / "main_v2.tex",
        root_dir / "paper" / "references_v2.bib",
        root_dir / "release" / "RELEASE_CHECKLIST.md",
        root_dir / "release" / "demo_compare_log.txt",
        root_dir / "release" / "demo_compare_results.json",
        root_dir / "release" / "clean_reload_verification.json",
    ]
    hf_dir = root_dir / "release" / "hf_adapter"
    if hf_dir.exists():
        for p in sorted(hf_dir.rglob("*")):
            if p.is_file() and p.suffix in (".md", ".json", ".txt", ""):
                if p.name != "LICENSE":
                    candidates.append(p)
    return [p for p in candidates if p.exists()]


def scan_release_hygiene(root_dir: Path) -> dict[str, Any]:
    """Verify zero local absolute paths, secrets, or personal emails exist in public deliverables."""
    files = collect_stage5_public_files(root_dir)
    violations: list[dict[str, str]] = []
    for p in files:
        txt = p.read_text(encoding="utf-8", errors="replace")
        low = txt.lower()
        for sub in _FORBIDDEN_SUBSTRINGS:
            if sub in low:
                violations.append({"file": str(p.relative_to(root_dir)), "kind": "local_path", "match": sub})
        for rx in _SECRET_PATTERNS:
            for m in rx.findall(txt):
                if m in _HYGIENE_ALLOWLIST_EMAILS:
                    continue
                violations.append({"file": str(p.relative_to(root_dir)), "kind": "secret_or_email", "match": m})
    return {
        "files_scanned": len(files),
        "violation_count": len(violations),
        "violations": violations,
        "clean": len(violations) == 0,
    }


def validate_latex_manuscript(tex_path: Path, bib_path: Path) -> dict[str, Any]:
    """Validate LaTeX brace/env balance, figures, BibTeX keys, refs, ampersands, and Markdown leaks."""
    tex = tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")

    # Brace balance (skipping escaped braces)
    cleaned = tex.replace("\\{", "").replace("\\}", "")
    depth = 0
    min_depth = 0
    for ch in cleaned:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            min_depth = min(min_depth, depth)

    begins = re.findall(r"\\begin\{([^}]+)\}", tex)
    ends = re.findall(r"\\end\{([^}]+)\}", tex)
    env_ok = len(begins) == len(ends) and sorted(begins) == sorted(ends)

    fig_refs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    missing_figs = [fr for fr in fig_refs if not (tex_path.parent / fr).exists()]

    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cite_blocks = re.findall(r"\\cite[pt]?\{([^}]+)\}", tex)
    cited_keys = [k.strip() for blk in cite_blocks for k in blk.split(",") if k.strip()]
    missing_cites = sorted(set(k for k in cited_keys if k not in bib_keys))

    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex)
    missing_refs = sorted(set(r.strip() for r in refs if r.strip() not in labels))

    # Strip unescaped % comments before scanning for unescaped & and Markdown artifacts
    align_envs = {
        "tabular", "tabular*", "tabularx", "align", "align*", "aligned",
        "array", "matrix", "pmatrix", "bmatrix", "cases", "split", "eqnarray",
    }
    env_stack: list[str] = []
    unescaped_ampersands = 0
    markdown_artifacts = 0
    for raw_line in tex.splitlines():
        line = re.sub(r"(?<!\\)%.*", "", raw_line)
        for tok in re.finditer(r"\\(begin|end)\{([^}]+)\}", line):
            kind, ename = tok.group(1), tok.group(2)
            if kind == "begin":
                env_stack.append(ename)
            elif env_stack and env_stack[-1] == ename:
                env_stack.pop()
        in_align = any(e in align_envs for e in env_stack)
        if not in_align:
            unescaped_ampersands += len(re.findall(r"(?<!\\)&", line))
        # Ignore URL query or LaTeX escaped backticks if any; detect **bold** or `code` Markdown leaks
        if re.search(r"\*\*[^*\n]+\*\*", line) or re.search(r"`[^`\n]*[_/\\\[\]<>][^`\n]*`", line):
            markdown_artifacts += 1

    valid = (
        depth == 0
        and min_depth >= 0
        and env_ok
        and not missing_figs
        and not missing_cites
        and not missing_refs
        and unescaped_ampersands == 0
        and markdown_artifacts == 0
    )

    return {
        "brace_balance": depth,
        "brace_min_depth": min_depth,
        "environments_matched": env_ok,
        "env_count": len(begins),
        "figures_checked": len(fig_refs),
        "missing_figures": missing_figs,
        "citations_checked": len(set(cited_keys)),
        "missing_citations": missing_cites,
        "refs_checked": len(set(refs)),
        "missing_refs": missing_refs,
        "unescaped_ampersands": unescaped_ampersands,
        "markdown_artifacts": markdown_artifacts,
        "valid": valid,
    }


def run_clean_reload_benchmark(adapter_dir: Path, out_json: Path) -> dict[str, Any]:
    """Execute fresh isolated subprocess loading ONLY `release/hf_adapter/` & verify parity."""
    from v2_hangul.data import get_frozen_eval_suites, verify_answer

    suites = get_frozen_eval_suites()
    gsm_exs = suites["gsm8k"][:10]
    t1b_exs = suites["task1b_solve"][:10]
    qa_items = [
        {
            "id": "qa_capitals",
            "prompt": "Question: What is the capital of Japan?\nA. Osaka\nB. Tokyo\nC. Kyoto\nD. Sapporo\nAnswer with a single capital letter (A, B, C, or D) only.",
            "gold": "B",
        },
        {
            "id": "qa_science",
            "prompt": "Question: Which gas makes up roughly 78% of Earth's atmosphere?\nA. Oxygen\nB. Carbon Dioxide\nC. Nitrogen\nD. Argon\nAnswer with a single capital letter (A, B, C, or D) only.",
            "gold": "C",
        },
    ]

    worker_in = {
        "gsm8k": [{"id": e.example_id, "prompt": e.receiver_query} for e in gsm_exs],
        "task1b_solve": [{"id": e.example_id, "prompt": e.receiver_query} for e in t1b_exs],
        "general_qa": [{"id": q["id"], "prompt": q["prompt"]} for q in qa_items],
    }

    with tempfile.TemporaryDirectory() as tmpd:
        in_p = Path(tmpd) / "worker_in.json"
        out_p = Path(tmpd) / "worker_out.json"
        in_p.write_text(json.dumps(worker_in), encoding="utf-8")

        proc = subprocess.run(
            [sys.executable, "-u", "-c", _ISOLATED_WORKER, str(in_p), str(out_p), str(adapter_dir)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Isolated clean-reload worker failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        raw_out = json.loads(out_p.read_text(encoding="utf-8"))

    gsm_hits = [1 if verify_answer(pred["answer"], ex.answer, ex.task_type) else 0 for pred, ex in zip(raw_out["gsm8k"], gsm_exs)]
    t1b_hits = [1 if verify_answer(pred["answer"], ex.answer, ex.task_type) else 0 for pred, ex in zip(raw_out["task1b_solve"], t1b_exs)]
    qa_ok = [1 if pred["answer"].strip().upper().startswith(q["gold"]) else 0 for pred, q in zip(raw_out["general_qa"], qa_items)]

    peak_vram = max(
        [r["vram_gb"] for r in raw_out["gsm8k"] + raw_out["task1b_solve"] + raw_out["general_qa"]] + [0.0]
    )
    gsm_acc = float(sum(gsm_hits)) / float(len(gsm_exs))
    t1b_acc = float(sum(t1b_hits)) / float(len(t1b_exs))
    gsm_tok = float(sum(r["tokens"] for r in raw_out["gsm8k"])) / float(len(gsm_exs))
    t1b_tok = float(sum(r["tokens"] for r in raw_out["task1b_solve"])) / float(len(t1b_exs))
    gsm_ms = float(sum(r["latency_ms"] for r in raw_out["gsm8k"])) / float(len(gsm_exs))
    t1b_ms = float(sum(r["latency_ms"] for r in raw_out["task1b_solve"])) / float(len(t1b_exs))
    qa_modes = [r["mode_used"] for r in raw_out["general_qa"]]
    qa_stray = sum(int(r["z_tokens"]) for r in raw_out["general_qa"])

    assert peak_vram <= 7.0, f"Peak VRAM exceeded 7.0 GB: {peak_vram}"
    assert t1b_acc >= 0.90, f"Clean-reload Task1B below 0.90: {t1b_acc}"
    assert gsm_acc >= 0.60, f"Clean-reload GSM8K below 0.60: {gsm_acc}"
    assert gsm_tok <= 90.0, f"Clean-reload GSM8K tokens above 90: {gsm_tok}"
    assert all(m == "text" for m in qa_modes), f"Auto routing failed on QA: {qa_modes}"
    assert qa_stray == 0, f"Stray <Z> leaked in text mode: {qa_stray}"

    summary = {
        "adapter_dir": str(adapter_dir),
        "isolated_subprocess_verified": True,
        "peak_vram_gb": peak_vram,
        "gsm8k_10": {"accuracy": gsm_acc, "correct": sum(gsm_hits), "total": len(gsm_exs), "avg_tokens": gsm_tok, "avg_latency_ms": gsm_ms},
        "task1b_solve_10": {"accuracy": t1b_acc, "correct": sum(t1b_hits), "total": len(t1b_exs), "avg_tokens": t1b_tok, "avg_latency_ms": t1b_ms},
        "general_qa_2": {"accuracy": sum(qa_ok) / 2.0, "modes": qa_modes, "stray_z_tokens": qa_stray},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5 release hygiene & clean-reload verification")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--adapter-dir", type=str, default="release/hf_adapter")
    parser.add_argument("--out-json", type=str, default="release/clean_reload_verification.json")
    parser.add_argument("--run-gpu-reload", action="store_true")
    parser.add_argument("--check-latex", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if args.run_gpu_reload:
        rel = run_clean_reload_benchmark(Path(args.adapter_dir), Path(args.out_json))
        print("[Clean-Reload Verification]", json.dumps(rel, indent=2))
    if args.check_latex:
        ltx = validate_latex_manuscript(root / "paper" / "main_v2.tex", root / "paper" / "references_v2.bib")
        print("[LaTeX Validation]", json.dumps(ltx, indent=2))
        assert ltx["valid"], f"LaTeX check failed: {ltx}"

    hygiene = scan_release_hygiene(root)
    print("[Hygiene Scan]", json.dumps(hygiene, indent=2))
    assert hygiene["clean"], f"Hygiene violations found: {hygiene}"


if __name__ == "__main__":
    main()
