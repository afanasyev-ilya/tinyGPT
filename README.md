

### train model

```
cd tinyGPT_train
python3 ./shakespeare.py --train
```

### inference

Main point of this project is to memorize KV-cache structure for decode stage. After we trained the model:

```
python3 ./shakespeare.py --load ./tinygpt_model.pt --tokens 2000
```

Results into:
```
Generation took 16.9763 seconds
```

vs (using KV-cache):

```
python3 ./shakespeare.py --load ./tinygpt_model.pt --tokens 2000 --kv
```
Results into:
```
Generation took 15.8209 seconds
```

why this is happening? this is because our model is not attention-bound (small batch, lots of unfused kernels, etc). To address this, we do the following:

1) use Flash Attention and BF16
2) use ROPE instead of pos encoding
3) use torch compiler (fuses more kernels)
4) use batch size > 1, e.g. 64 (more compute per kernel)
5) fuse QKV

This features are dropped into optTinyGPT.py file:

```
python3 ./shakespeare.py --load ./tinygpt_model.pt --tokens 255 --bf16 --batch_size 128 --opt
Generation took 23.7522 seconds
```

```
python3 ./shakespeare.py --load ./tinygpt_model.pt --tokens 255 --bf16 --batch_size 128 --opt --kv
Generation took 1.8248 seconds
```

### advanced optimizations

Small, self-contained implementations live in `advanced_optimizations/`.
`advanced_optimizations/README.md` describes the underlying LLM operations
(math, shapes, toy examples) for DeepSeek and GigaChat.

```
advanced_optimizations/
  mha_base.py   base model: multi-head attention, everything else starts from it
  README.md     LLM operations reference
  mha/          bigram, single-head and MHA + FFN + LayerNorm variants
  dsa/          DeepSeek Sparse Attention (DSA indexer, MISA)
  moe/          Mixture of Experts: sigmoid router, top-k, shared expert
  latent_moe/   LatentMoE with a full-width router and shared expert
  gdn/          Gated DeltaNet / linear attention
  attention_residuals/  full tinyGPT with attention over depth + training scripts
  engram/       character n-gram memory, contextual gate and causal convolution
```

Run the scripts from their own folder (they read `input.txt` by a relative path):

```bash
cd advanced_optimizations/moe && python3 moe.py
```

The Gated DeltaNet path starts from the same Q/K/V operations as
`mha_base.py`, derives recurrent linear attention, and then adds Delta Rule,
alpha decay and beta write strength:

```bash
python3 advanced_optimizations/gdn/linear_attention.py
python3 advanced_optimizations/gdn/gdn.py
```

Open `advanced_optimizations/gdn/gdn_explained.html` for the illustrated
prefill/decode walkthrough and the mapping to GigaChat/TensorRT-LLM.

### Attention Residuals

[`attention_residuals/`](advanced_optimizations/attention_residuals/README.md)
contains a complete character-level tinyGPT with **Full Attention Residuals**.
Each attention/FFN input and the final LM-head input selects a weighted mixture
of the embedding and earlier branch outputs. A learned query scores RMS-normalized
keys; softmax runs over depth independently for every token. Ordinary causal
self-attention remains in the model. Block AttnRes is described but not implemented.

Train on the included Shakespeare data using one GPU, then generate:

```bash
CUDA_VISIBLE_DEVICES=0 python3 advanced_optimizations/attention_residuals/train.py \
  --dtype bf16 --out-dir advanced_optimizations/attention_residuals/runs/shakespeare
CUDA_VISIBLE_DEVICES=0 python3 advanced_optimizations/attention_residuals/generate.py \
  advanced_optimizations/attention_residuals/runs/shakespeare/checkpoint.pt \
  --dtype bf16 --tokens 1000
```

The folder README explains tensor shapes, token-specific selection, memory costs,
CPU smoke checks and checkpoint contents. The model comments focus on AttnRes.

Use `--residual-mode standard` with the same training script for a conventional
residual baseline. A [matched one-B200 comparison](advanced_optimizations/attention_residuals/README.md#сравнение-с-обычными-residuals-на-той-же-b200)
includes loss curves, time and memory: at 3000 steps / seed 1337, validation loss
was 1.4999 for standard residuals versus 1.5078 for Full AttnRes. The naive
Full AttnRes implementation used 2.61× the training time and 3.96× peak allocated
memory. Raw metrics and plots are included for review in GitHub.
These measurements used the earlier SDPA version; the current teaching model
spells out causal self-attention with QK, masking, softmax and weighted sum.

### Engram

[`engram/`](advanced_optimizations/engram/README.md) adds a learned memory
branch before the second Transformer block. Try the demo without training.
The last character in `in the` and `of the` retrieves the same six rows for
`he`, `the` and ` the`. The preceding attention block lets the gate depend
on the rest of the prefix.

```bash
python3 advanced_optimizations/engram/demo.py
```

The walkthrough includes Shakespeare training, checkpoint generation,
and a comparison with the same tinyGPT backbone using standard residuals.

### LatentMoE

[`latent_moe/`](advanced_optimizations/latent_moe/README.md) starts from
the existing MoE. Each token is projected down once, processed by the selected
experts, and projected back after their outputs are combined. The router
and shared expert still see the full token.

```bash
python3 advanced_optimizations/latent_moe/toy.py --mix
python3 advanced_optimizations/latent_moe/toy.py
python3 advanced_optimizations/latent_moe/demo.py --prompt "ROMEO:"
```

The `--mix` example follows the matrices in the walkthrough. Without the flag,
two different tokens produce identical latent vectors and take different
routes. The walkthrough compares standard MoE, LatentMoE and a variant with
twice as many experts on Shakespeare.
