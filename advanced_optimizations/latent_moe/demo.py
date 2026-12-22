"""Печатает маршрут каждого символа в одном блоке tinyGPT."""

import argparse
from pathlib import Path

import torch

from generate import load_model
from model import ModelConfig, TinyGPT


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument("--prompt", default="ROMEO:")
    parser.add_argument("--layer", type=int, default=0, help="Block number, starting at zero")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.checkpoint:
        model, chars = load_model(args.checkpoint)
    else:
        torch.manual_seed(1337)
        chars = sorted(set((Path(__file__).resolve().parents[2] / "input.txt").read_text()))
        model = TinyGPT(ModelConfig(len(chars), n_embd=64, n_heads=4, n_layers=2,
                                    latent_dim=32, expert_hidden=64))
        print("Случайные веса. Можно передать checkpoint первым аргументом.")
    model.to(args.device).eval()
    if not 0 <= args.layer < len(model.blocks):
        parser.error("layer outside model")
    if not 0 < len(args.prompt) <= model.config.block_size or not set(args.prompt) <= set(chars):
        parser.error("Use 1..block_size characters from the training vocabulary")

    # Доходим до нужного блока тем же путём, что TinyGPT.forward и Block.forward.
    ids = torch.tensor([[chars.index(ch) for ch in args.prompt]], device=args.device)
    pos = torch.arange(ids.size(1), device=args.device)
    x = model.token_embedding_table(ids) + model.position_embedding_table(pos)
    for block in model.blocks[:args.layer]:
        x = block(x)
    block = model.blocks[args.layer]
    x = x + block.sa(block.ln1(x))
    h = block.ln2(x)[0]
    moe = block.moe
    idx, w = moe.router(h)
    z = moe.down(h)
    print(f"{model.config.mode}, блок {args.layer}, h {tuple(h.shape)} → z {tuple(z.shape)}")
    for t, ch in enumerate(args.prompt):
        routes = [f"E{e} × {weight:.3f}" for e, weight in zip(idx[t].tolist(), w[t].tolist())]
        print(f"{t:2} {ch!r:5} {' + '.join(routes)}")

    # Для последней позиции повторяем toy.py уже с обученными матрицами.
    mixed = torch.zeros_like(z[-1])
    for slot, e in enumerate(idx[-1].tolist()):
        mixed += w[-1, slot] * moe.experts[e](z[-1])
    routed = moe.up(mixed)
    shared = moe.shared_expert(h[-1])
    delta = moe(h[None])[0, -1]
    torch.testing.assert_close(delta, shared + routed, rtol=1e-4, atol=1e-5)
    print(f"\nПоследний символ {args.prompt[-1]!r}, первые 4 координаты каждого вектора")
    for name, v in [("h", h[-1]), ("z", z[-1]), ("mixed", mixed), ("routed", routed),
                    ("shared", shared), ("Δx", delta), ("x", x[0, -1]), ("x + Δx", x[0, -1] + delta)]:
        values = " ".join(f"{number:8.4f}" for number in v[:4].tolist())
        print(f"{name:7} [{v.numel():3}]  {values}")


if __name__ == "__main__":
    main()
