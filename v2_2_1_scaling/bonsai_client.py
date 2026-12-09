"""Llama.cpp HTTP server manager & client for Ternary-Bonsai-27B + live multi-process nvidia-smi telemetry."""

from __future__ import annotations

from dataclasses import dataclass
import glob
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any
import urllib.error
import urllib.request

from huggingface_hub import hf_hub_download

PRISM_SERVER_BIN = Path("/root/prism_llama_cpp/llama-prism-b12303-ba8becb/llama-server")
NVIDIA_LIB_ROOT = Path("/root/ai_lang_venv/lib/python3.12/site-packages/nvidia")


def query_nvidia_smi_vram_gb() -> dict[str, Any]:
    """Return actual total GPU memory used (GB) across ALL processes (llama-server + PyTorch)."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    used_mb, total_mb, free_mb = [float(x.strip()) for x in out.splitlines()[0].split(",")]

    procs_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    procs: list[dict[str, Any]] = []
    for ln in procs_out.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 3:
            try:
                pv = float(parts[2]) / 1024.0
            except ValueError:
                pv = None
            procs.append({"pid": int(parts[0]), "name": parts[1], "vram_gb": pv})
    return {
        "used_gb": used_mb / 1024.0,
        "total_gb": total_mb / 1024.0,
        "free_gb": free_mb / 1024.0,
        "processes": procs,
    }


def resolve_gguf_path(repo_id: str, filename: str) -> str:
    return hf_hub_download(repo_id=repo_id, filename=filename)


def _build_ld_library_path(server_bin: Path) -> str:
    dirs = [str(server_bin.parent)]
    for lib_dir in sorted(glob.glob(str(NVIDIA_LIB_ROOT / "*" / "lib"))):
        dirs.append(lib_dir)
    if os.environ.get("LD_LIBRARY_PATH"):
        dirs.append(os.environ["LD_LIBRARY_PATH"])
    return ":".join(dict.fromkeys(dirs))


@dataclass
class BonsaiResponse:
    text: str
    reasoning_content: str
    content: str
    prompt_tokens: int
    completion_tokens: int
    wall_ms: float
    decode_tok_s: float
    finish_reason: str
    raw_json: dict[str, Any]


class LlamaServerManager:
    """Context manager launching PrismML llama-server with Ternary MTP & health polling."""

    def __init__(
        self,
        model_path: str | Path,
        host: str = "127.0.0.1",
        port: int = 8089,
        ctx_size: int = 16384,
        n_parallel: int = 1,
        use_mtp: bool = True,
        kv_cache_type: str = "q8_0",
        server_bin: Path = PRISM_SERVER_BIN,
        reasoning_format: str | None = None,
        log_path: str | Path | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self.host = host
        self.port = int(port)
        self.ctx_size = int(ctx_size)
        self.n_parallel = int(n_parallel)
        self.use_mtp = bool(use_mtp)
        self.kv_cache_type = kv_cache_type
        self.server_bin = Path(server_bin)
        self.reasoning_format = reasoning_format
        self.log_path = Path(log_path) if log_path else Path(f"/tmp/llama_server_{self.port}.log")
        self.proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None
        self.base_url = f"http://{self.host}:{self.port}"

    def __enter__(self) -> "LlamaServerManager":
        if not self.server_bin.exists():
            raise FileNotFoundError(f"llama-server binary not found: {self.server_bin}")
        cmd = [
            str(self.server_bin),
            "-m",
            self.model_path,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "-ngl",
            "99",
            "-fa",
            "on",
            "-c",
            str(self.ctx_size),
            "-b",
            "512",
            "-ub",
            "512",
            "-np",
            str(self.n_parallel),
            "--min-p",
            "0",
            "--reasoning",
            "auto",
        ]
        if self.kv_cache_type and self.kv_cache_type != "f16":
            cmd += ["--cache-type-k", self.kv_cache_type, "--cache-type-v", self.kv_cache_type]
        if self.reasoning_format:
            cmd += ["--reasoning-format", self.reasoning_format]
        if self.use_mtp:
            cmd += [
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-min",
                "0",
                "--spec-draft-n-max",
                "3",
                "--spec-draft-p-min",
                "0.1",
            ]

        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = _build_ld_library_path(self.server_bin)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self._log_fh, stderr=subprocess.STDOUT, env=env, text=True)

        deadline = time.perf_counter() + 120.0
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                log_tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
                raise RuntimeError(f"llama-server exited prematurely ({self.proc.returncode}):\n{log_tail}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))
                        if data.get("status") == "ok":
                            return self
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"llama-server failed to pass /health within 120s. Check {self.log_path}")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.proc = None
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 2048,
        reasoning_effort: str = "medium",
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        grammar: str | None = None,
        timeout_s: float = 180.0,
    ) -> BonsaiResponse:
        payload: dict[str, Any] = {
            "model": "bonsai-27b",
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "min_p": 0.0,
            "stream": False,
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if grammar:
            payload["grammar"] = grammar

        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        wall_ms = (time.perf_counter() - t0) * 1000.0

        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = str(msg.get("content") or "")
        rc = str(msg.get("reasoning_content") or "")
        usage = raw.get("usage") or {}
        timings = raw.get("timings") or {}
        prompt_toks = int(usage.get("prompt_tokens", timings.get("prompt_n", 0)))
        comp_toks = int(usage.get("completion_tokens", timings.get("predicted_n", 0)))
        pred_ms = float(timings.get("predicted_ms", 0.0))
        tok_s = float(timings.get("predicted_per_second", (comp_toks / (pred_ms / 1000.0)) if pred_ms > 0 else (comp_toks / max(wall_ms / 1000.0, 1e-6))))
        full_text = f"<think>\n{rc}\n</think>\n{content}" if rc else content
        return BonsaiResponse(
            text=full_text,
            reasoning_content=rc,
            content=content,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            wall_ms=wall_ms,
            decode_tok_s=tok_s,
            finish_reason=str(choice.get("finish_reason", "")),
            raw_json=raw,
        )
