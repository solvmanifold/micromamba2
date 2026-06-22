# micromamba2

The most atomic way to train and run inference for a **Mamba-2** in pure, dependency-free Python.
One file, no NumPy, no PyTorch — just the algorithm.

```bash
python3 micromamba2.py
```

## Lineage

This is a direct descendant of Andrej Karpathy's **[microgpt.py](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95)**
("The most atomic way to train and run inference for a GPT in pure, dependency-free Python").
The scaffold is his — the `Value` autograd engine, the Adam optimizer, the character-level names
dataset, and the training/inference loops are kept almost verbatim so you can diff the two files and
see *exactly* what changes when you swap a Transformer for a state-space model. All credit for that
scaffold goes to Karpathy; this file only replaces the model.

It is the first of a trilogy meant to be read in order:

1. **`micromamba2`** (this repo) — the Mamba-2 SSM, alone and uncluttered.
2. **`micronemotron3`** — the same SSM block living next to attention and MLP layers in a
   Nemotron-style *hybrid*, so you see why you'd combine them.
3. Karpathy's **microgpt** — the pure-attention baseline to contrast against.

## What a Mamba-2 is, in one screen

Instead of attention, the sequence is mixed by a **linear recurrence** over a fixed-size hidden
state `H` (per head, shape `head_dim × d_state`). For each token:

```
a_t = exp(dt_t · A)                       # scalar decay per head, A = -exp(A_log) < 0
H_t = a_t · H_{t-1} + (dt_t · x_t) ⊗ B_t   # forget a little, then write the new input into memory
y_t = H_t @ C_t + D · x_t                  # read a summary out of memory + a skip connection
```

The things worth internalizing:

- **The state is fixed-size.** Unlike an attention KV-cache that grows with the sequence, `H` is the
  same size at token 1 and token 1,000,000. That's why SSMs are cheap and constant-memory per step.
- **`B`, `C`, and `dt` are computed from the input** (the `in_proj` matrix). This is *selectivity*:
  the model decides, per token, how much to write (`dt`), what to write (`B`), and what to read (`C`).
- **`A` is a single scalar per head.** This "scalar × identity" simplification is the headline change
  from Mamba-1 → Mamba-2 (the "state space duality" / SSD form). It's what makes the math tractable.
- **A short causal depthwise conv** runs before the recurrence — Mamba's signature local mixing. Its
  streaming window cache is the structural cousin of an attention KV-cache, but bounded.
- **No position embeddings.** Order is encoded by the recurrence itself.

## Config (edit the top of the file)

`n_layer=2`, `n_embd=24`, `expand=2`, `n_head=6`, `d_state=12`, `d_conv=4` → ~10.4K params.

## Result

After 1000 steps on the names dataset, loss drops from ~3.30 (`ln(vocab)`) to **~2.31**, and the model
hallucinates plausible names: `marie`, `sonia`, `sana`, `kalii`, `esha`, `vaya`, …

Pure-Python autograd is slow on purpose (clarity over speed) — a full run is ~13 minutes on CPU.

## References

- Karpathy, **microgpt.py** — the scaffold this is built on: https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95
- Dao & Gu, **"Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality"** (Mamba-2), 2024: https://arxiv.org/abs/2405.21060
- Gu & Dao, **"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"** (Mamba-1), 2023: https://arxiv.org/abs/2312.00752
