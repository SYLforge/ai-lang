"""Stage verification and publisher for AI-Lang v2.4.0 Hugging Face repositories.

Defaults to `--dry-run` so no live upload happens unless `--push` is explicitly passed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Sequence

import yaml


DEFAULT_NAMESPACE = "sanz7"
DEFAULT_TAG = "v2.4.0"
LOCAL_LEAK_RE = re.compile(
    r"(?:[a-zA-Z]:[/\\]Users|/mnt/[a-zA-Z]/|" + "file:" + r"///|[a-zA-Z]:\\내 드라이브)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RepoSpec:
    suffix: str
    repo_type: str  # "model" or "dataset"
    required_files: tuple[str, ...]


REPO_SPECS: tuple[RepoSpec, ...] = (
    RepoSpec(
        suffix="ai-lang-v2.4.0-qwen3.5-4b",
        repo_type="model",
        required_files=(
            "README.md",
            "config.json",
            "model.safetensors.index.json",
            "model.safetensors-00001-of-00002.safetensors",
            "model.safetensors-00002-of-00002.safetensors",
            "oplora_adapter/adapter_config.json",
            "oplora_adapter/adapter_model.safetensors",
            "hsrm_release.pt",
            "locked_config.json",
            "merge_parity_audit.json",
            "v2_4_0_release_eval.json",
            "fig_v2_4_0_release_pareto.png",
        ),
    ),
    RepoSpec(
        suffix="ai-lang-v2.4.0-gemma4-e4b-oplora",
        repo_type="model",
        required_files=(
            "README.md",
            "adapter_config.json",
            "adapter_model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "merge_parity_audit.json",
            "fig_v2_4_0_release_pareto.png",
        ),
    ),
    RepoSpec(
        suffix="ai-lang-v2.4.0-declarative-corpus",
        repo_type="dataset",
        required_files=(
            "README.md",
            "train.jsonl",
            "contamination_audit.json",
            "qwen_distill_stats.json",
        ),
    ),
)


def parse_yaml_frontmatter(markdown_path: Path) -> dict:
    """Parse YAML frontmatter block from a Hugging Face README card."""
    text = markdown_path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        raise ValueError(f"{markdown_path}: missing leading '---' YAML frontmatter fence")
    parts = text.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"{markdown_path}: incomplete YAML frontmatter block")
    loaded = yaml.safe_load(parts[1])
    if not isinstance(loaded, dict):
        raise ValueError(f"{markdown_path}: frontmatter did not parse to a YAML mapping")
    return loaded


def validate_staging_repo(repo_dir: Path, spec: RepoSpec) -> dict:
    """Validate staged files, frontmatter YAML, and path-leak hygiene for one repository."""
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"Missing staging directory: {repo_dir}")

    missing = [rel for rel in spec.required_files if not (repo_dir / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required files in {repo_dir.name}: {missing}")

    meta = parse_yaml_frontmatter(repo_dir / "README.md")
    if "license" not in meta:
        raise ValueError(f"{repo_dir.name}/README.md: missing 'license' in YAML frontmatter")

    leaks: list[str] = []
    file_count = 0
    total_bytes = 0
    for path in sorted(repo_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlink not permitted in HF staging: {path}")
        if path.is_file():
            file_count += 1
            total_bytes += path.stat().st_size
            if path.suffix.lower() in {".md", ".json", ".yaml", ".yml", ".txt", ".py"}:
                content = path.read_text(encoding="utf-8", errors="ignore")
                if LOCAL_LEAK_RE.search(content):
                    leaks.append(str(path.relative_to(repo_dir)))

    if leaks:
        raise ValueError(f"Local absolute path leak detected in {repo_dir.name}: {leaks}")

    if spec.suffix.endswith("declarative-corpus"):
        lines = (repo_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        audit = json.loads((repo_dir / "contamination_audit.json").read_text(encoding="utf-8"))
        if not audit.get("zero_contamination", False):
            raise ValueError(f"{repo_dir.name}: contamination_audit.json zero_contamination is False")
        expected_rows = int(audit["files"]["qwen_release_train.jsonl"]["rows"])
        if len(lines) != expected_rows:
            raise ValueError(f"{repo_dir.name}/train.jsonl row count {len(lines)} != audit {expected_rows}")

    return {
        "name": spec.suffix,
        "repo_type": spec.repo_type,
        "files": file_count,
        "total_gb": round(total_bytes / (1024**3), 4),
        "total_mb": round(total_bytes / (1024**2), 2),
        "license": meta.get("license"),
        "base_model": meta.get("base_model"),
    }


def run_publish(
    namespace: str = DEFAULT_NAMESPACE,
    staging_dir: Path | None = None,
    push: bool = False,
    tag: str = DEFAULT_TAG,
    repos: Sequence[str] | None = None,
) -> list[dict]:
    """Validate all staged repositories and optionally upload them to Hugging Face Hub."""
    root = Path(__file__).resolve().parent.parent
    stage_root = staging_dir if staging_dir is not None else root / "release_hf"
    selected = set(repos) if repos else None

    summaries: list[dict] = []
    for spec in REPO_SPECS:
        if selected and spec.suffix not in selected:
            continue
        repo_dir = stage_root / spec.suffix
        info = validate_staging_repo(repo_dir, spec)
        info["repo_id"] = f"{namespace}/{spec.suffix}"
        summaries.append(info)

    from huggingface_hub import HfApi

    api = HfApi()
    try:
        who = api.whoami()
        auth_user = who.get("name", "<authenticated>")
    except Exception:
        auth_user = None

    print(f"HF Staged Validation Summary (push={push}, auth_user={auth_user or 'not_logged_in'}):")
    for item in summaries:
        print(
            f"  - [{item['repo_type']:7s}] {item['repo_id']} | files={item['files']:2d} | "
            f"size={item['total_mb']:8.2f} MB ({item['total_gb']:.3f} GB) | license={item['license']}"
        )

    if not push:
        print("DRY-RUN complete. Re-run with `--push` after verifying git/HF readiness.")
        return summaries

    if not os.environ.get("HF_TOKEN") and not auth_user:
        raise RuntimeError("Hugging Face authentication required for `--push`. Run `hf auth login` or set HF_TOKEN.")

    for spec in REPO_SPECS:
        if selected and spec.suffix not in selected:
            continue
        repo_id = f"{namespace}/{spec.suffix}"
        repo_dir = stage_root / spec.suffix
        api.create_repo(repo_id=repo_id, repo_type=spec.repo_type, exist_ok=True)
        api.upload_folder(
            folder_path=str(repo_dir),
            repo_id=repo_id,
            repo_type=spec.repo_type,
            commit_message=f"Release AI-Lang {tag}",
        )
        if tag:
            api.create_tag(repo_id=repo_id, tag=tag, repo_type=spec.repo_type, exist_ok=True)
        print(f"PUSHED: {repo_id} ({spec.repo_type}, tag={tag})")

    return summaries


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate and publish AI-Lang v2.4.0 Hugging Face repositories.")
    parser.add_argument("--namespace", type=str, default=DEFAULT_NAMESPACE, help="Hugging Face user or org namespace.")
    parser.add_argument("--staging-dir", type=str, default=None, help="Path to local release_hf directory.")
    parser.add_argument("--dry-run", action="store_true", help="Validate staged folders without uploading (default).")
    parser.add_argument("--push", action="store_true", help="Upload staged repositories to Hugging Face Hub.")
    parser.add_argument("--tag", type=str, default=DEFAULT_TAG, help="Git/Hub tag to attach on `--push`.")
    parser.add_argument("--repos", nargs="*", default=None, help="Optional subset of repository folder names.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.dry_run and args.push:
        parser.error("Cannot specify both --dry-run and --push.")
    run_publish(
        namespace=args.namespace,
        staging_dir=(Path(args.staging_dir) if args.staging_dir else None),
        push=bool(args.push),
        tag=args.tag,
        repos=args.repos,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
