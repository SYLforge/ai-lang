"""Smoke test verifying Qwen3.5 loading, hidden states, text-only LoRA, and prefix injection."""

import torch

from ai_lang.models import (
    apply_text_lora,
    extract_hidden_states,
    forward_with_prefix,
    generate_with_prefix,
    get_embed_rms,
    get_text_hidden_size,
    load_causal_lm,
)


def main() -> None:
    m, tok = load_causal_lm("Qwen/Qwen3.5-0.8B")
    dim = get_text_hidden_size(m)
    rms = get_embed_rms(m)
    print(f"Loaded Qwen3.5-0.8B | text_dim={dim} | embed_rms={rms:.5f}")

    m = apply_text_lora(m, r=8)
    m.print_trainable_parameters()

    enc = tok(["Hello, AI-Lang world!"], return_tensors="pt").to("cuda")
    h = extract_hidden_states(m, enc["input_ids"], enc["attention_mask"])
    print("Hidden shape:", h.shape)

    pref = torch.randn(1, 4, dim, device="cuda", dtype=torch.bfloat16) * rms
    loss, logits = forward_with_prefix(
        m, pref, enc["input_ids"], enc["attention_mask"], labels=enc["input_ids"]
    )
    print("Prefix forward loss:", float(loss), "logits:", logits.shape)

    gen = generate_with_prefix(m, tok, pref, enc["input_ids"], enc["attention_mask"], max_new_tokens=8)
    print("Prefix generate:", gen)


if __name__ == "__main__":
    main()
