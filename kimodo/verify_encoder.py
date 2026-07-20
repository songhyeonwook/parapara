#!/usr/bin/env python3
"""Decisive check: did the LLM2Vec LoRA adapters actually attach, or did the
transformers-5.1 MISSING/UNEXPECTED report mean they silently no-op'd?

lora_B is zero-initialized and only becomes nonzero after training. Both
McGill adapters are trained, so nonzero lora_B norms => weights loaded from
checkpoint; near-zero => PEFT created fresh slots and the checkpoint keys
were dropped (the report was real). Also probes prompt sensitivity."""
import os

os.environ["TEXT_ENCODER_DEVICE"] = "cpu"
os.environ["TEXT_ENCODERS_DIR"] = "/home/shw/pinocchio/kimodo/text_encoders"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import torch  # noqa: E402
import sys  # noqa: E402
sys.path.insert(0, "/home/shw/pinocchio/kimodo/kimodo")
from kimodo.model.llm2vec.llm2vec_wrapper import LLM2VecEncoder  # noqa: E402

enc = LLM2VecEncoder(
    base_model_name_or_path="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
    peft_model_name_or_path="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
    dtype="float32", llm_dim=4096, device="cpu")

m = enc.model.model  # underlying (peft) HF model
by_adapter = {}
n_b = 0
for name, p in m.named_parameters():
    if "lora_B" in name:
        n_b += 1
        tag = name.split("lora_B.")[1].split(".")[0]  # adapter name
        by_adapter.setdefault(tag, []).append(p.detach().float().norm().item())

print(f"\n=== lora_B parameter tensors found: {n_b} ===")
for tag, norms in by_adapter.items():
    arr = torch.tensor(norms)
    print(f"adapter '{tag}': {len(norms)} tensors | "
          f"mean|B|={arr.mean():.4f} max={arr.max():.4f} "
          f"nonzero={(arr > 1e-6).sum().item()}/{len(norms)}")

# prompt sensitivity: distinct prompts must give distinct embeddings
prompts = ["raise both arms high above the head",
           "keep both arms hanging down and stand still",
           "shake a cocktail shaker rhythmically",
           "raise both arms high overhead"]  # near-duplicate of #0
emb, lens = enc(prompts)
# mean-pool each prompt's token embeddings
vecs = []
o = 0
for L in lens:
    vecs.append(emb[o:o + L].float().mean(0))
    o += L
V = torch.stack(vecs)
V = V / V.norm(dim=1, keepdim=True)
S = V @ V.T
print("\n=== cosine similarity between prompt embeddings ===")
labels = ["arms-up", "arms-down", "cocktail", "arms-up2"]
print("          " + "".join(f"{l:>10s}" for l in labels))
for i, l in enumerate(labels):
    print(f"{l:>9s} " + "".join(f"{S[i, j]:10.3f}" for j in range(len(labels))))
print("\nexpect: arms-up vs arms-up2 HIGH (~>0.9); "
      "arms-up vs arms-down LOWER; all off-diagonal < 1.0")
