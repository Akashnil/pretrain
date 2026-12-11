"""Quick interactive prompt generation script for exported ModernGPT Hugging Face checkpoints."""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def sample_prompt(
    model_dir: str,
    prompt: str,
    max_new_tokens: int = 120,
    temperature: float = 0.75,
    top_k: int = 40,
    repetition_penalty: float = 1.12,
    device: str = "cuda",
    loaded=None,
) -> str:
    if loaded is not None:
        tok, model, dev = loaded
    else:
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

        tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True, trust_remote_code=True)
        tok.clean_up_tokenization_spaces = False
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            trust_remote_code=True,
            torch_dtype=dtype,
        ).to(dev)
        model.eval()

    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    ids = [int(bos)] + tok.encode(prompt, add_special_tokens=False)
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    max_ctx = getattr(model.config, "max_seq_len", 2048)

    generated: list[int] = []
    for _ in range(max_new_tokens):
        logits = model(x[:, -max_ctx:]).logits[:, -1, :].float()
        if repetition_penalty != 1.0 and x.size(1) > 1:
            seen = torch.unique(x[0, 1:])
            if seen.numel() > 0:
                sel = logits[0, seen]
                logits[0, seen] = torch.where(sel > 0, sel / repetition_penalty, sel * repetition_penalty)
        if temperature <= 0.0:
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            scaled = logits / temperature
            if top_k > 0:
                vals, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                scaled = scaled.masked_fill(scaled < vals[:, [-1]], float("-inf"))
            nxt = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1)
        tok_id = int(nxt.item())
        if tok_id == bos:
            break
        generated.append(tok_id)
        x = torch.cat([x, nxt], dim=1)

    return prompt + tok.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a trained ModernGPT checkpoint.")
    parser.add_argument(
        "--model",
        type=str,
        default="runs/stage1_139m_overnight_3080/final_model",
        help="Path to exported final_model directory.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="In computer science and machine learning, transformer models",
    )
    parser.add_argument("--max-new-tokens", type=int, default=140)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.12)
    parser.add_argument("--interactive", action="store_true", help="Enter interactive multi-prompt loop (model loads once).")
    args = parser.parse_args()

    if args.interactive:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=True)
        tok.clean_up_tokenization_spaces = False
        model = AutoModelForCausalLM.from_pretrained(
            args.model, trust_remote_code=True, torch_dtype=dtype
        ).to(dev)
        model.eval()
        print(f"Loaded `{args.model}` on {dev}. Type a prompt and press Enter (`quit` to exit).")
        while True:
            try:
                user_p = input("\nPrompt> ")
            except (EOFError, KeyboardInterrupt):
                break
            if not user_p.strip() or user_p.strip().lower() in ("quit", "exit"):
                break
            out = sample_prompt(
                model_dir=args.model,
                prompt=user_p,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                repetition_penalty=args.repetition_penalty,
                loaded=(tok, model, dev),
            )
            print("\n" + "-" * 72 + "\n" + out + "\n" + "-" * 72)
        return

    text = sample_prompt(
        model_dir=args.model,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
    )
    print("\n" + "=" * 72)
    print(text)
    print("=" * 72)


if __name__ == "__main__":
    main()
