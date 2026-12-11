"""Check that the image's PyTorch can run the kind of model KnowledgeOS uses, on this machine.

    python scripts/torch_smoke.py

Run by CI's `docker-build` job inside the built image, on x86 and natively on ARM64 (the
production server's architecture). It builds a BERT model of the same shape as the two the app
loads (384 wide; BAAI/bge-small-en-v1.5 has 12 layers, the MiniLM cross-encoder 6), with random
weights, and runs one forward pass. Random weights, so nothing is downloaded: CI never downloads
model weights (decision D9). The arithmetic PyTorch performs is the same as with the real weights.

Why it exists: on 2026-12-10 the image was built for ARM64 on an x86 laptop through emulation.
The real models did load and answer there (one embedding, one reranking), but the app's start-up
could not finish under emulation in a usable time, so a native ARM run is the honest check.
"""

import platform
import time

import torch
from sentence_transformers import CrossEncoder, SentenceTransformer  # noqa: F401  (imports only)
from transformers import BertConfig, BertModel


def main() -> int:
    start = time.time()
    config = BertConfig(hidden_size=384, num_hidden_layers=12, num_attention_heads=12, intermediate_size=1536)
    model = BertModel(config).eval()
    with torch.no_grad():
        out = model(input_ids=torch.randint(0, config.vocab_size, (20, 256)))
    shape = tuple(out.last_hidden_state.shape)
    if shape != (20, 256, 384) or not torch.isfinite(out.last_hidden_state).all():
        print(f"FAILED: unexpected output {shape}")
        return 1
    print(
        f"{platform.machine()}: torch {torch.__version__}, "
        f"BERT-384 forward pass on 20x256 tokens in {time.time() - start:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
