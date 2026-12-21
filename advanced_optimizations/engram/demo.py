"""Два префикса, один суффикс. Можно передать checkpoint после train.py."""

import argparse
from pathlib import Path

import torch

from generate import load_model
from model import ModelConfig, TinyGPT


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument("--prompts", nargs=2, default=["in the", "of the"])
    args = parser.parse_args()
    if args.checkpoint:
        model, chars = load_model(args.checkpoint)
        print(f"Checkpoint: {args.checkpoint}")
    else:
        torch.manual_seed(1337)
        data = Path(__file__).resolve().parents[2] / "input.txt"
        chars = sorted(set(data.read_text(encoding="utf-8")))
        config = ModelConfig(len(chars), block_size=64, n_embd=64, n_heads=4, n_layers=2)
        model = TinyGPT(config).eval()
        print("Случайные веса до обучения. Смотрим только на механику.")

    memory_layer = model.engram
    if memory_layer is None:
        parser.error("Для этой демонстрации нужен checkpoint с Engram")
    prompts = args.prompts
    stoi = {ch: i for i, ch in enumerate(chars)}
    n_max = memory_layer.max_ngram
    if not n_max <= len(prompts[0]) == len(prompts[1]) <= model.config.block_size:
        parser.error("Нужны две строки одинаковой длины от max_ngram до block_size")
    if prompts[0][-n_max:] != prompts[1][-n_max:]:
        parser.error(f"Для сравнения последние {n_max} символов должны совпадать")
    if not set("".join(prompts)) <= stoi.keys():
        parser.error("В строках есть символы вне словаря")
    idx = torch.tensor([[stoi[ch] for ch in prompt] for prompt in prompts])
    rows = memory_layer.addresses(idx)
    memory = memory_layer.lookup(rows)
    print("ID символов:", idx.tolist())
    print(f"Строки таблиц на последнем символе {prompts[0][-1]!r} для обоих префиксов")
    for n in range(2, memory_layer.max_ngram + 1):
        start = 2 * (n - 2)
        print(f"  {prompts[0][-n:]!r:7} {rows[:, -1, start:start + 2].tolist()}")
    print("Форма memory:", tuple(memory.shape))
    print("memory на последней позиции совпадает:", torch.equal(memory[0, -1], memory[1, -1]))

    # Повторяем начало TinyGPT.forward до места, где прибавляется память.
    x = model.token_embedding_table(idx) + model.position_embedding_table(torch.arange(idx.size(1)))
    for block in model.blocks[:model.config.engram_layer]:
        x = block(x)
    gate = memory_layer.gate(x, memory)
    value = memory_layer.value(memory)
    delta = memory_layer(x, memory)
    print(f"Перед блоком {model.config.engram_layer + 1}, последняя позиция")
    for b, prompt in enumerate(prompts):
        alpha = gate[b, -1, 0]
        print(f"  {prompt!r}  gate={alpha:.6f}  V[0]={value[b, -1, 0]:.6f}  "
              f"gate*V[0]={alpha * value[b, -1, 0]:.6f}  с conv Δx[0]={delta[b, -1, 0]:.6f}")


if __name__ == "__main__":
    main()
