"""Два токена из README. Сравните выбор признаков и их смешивание через --mix."""

import argparse
import math

import torch

from model import ModelConfig, MoE


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mix", action="store_true", help="Смешать все четыре признака, как в разделах 2–4 README")
    args = parser.parse_args()
    config = ModelConfig(vocab_size=2, n_embd=4, n_heads=1, expert_hidden=1, latent_dim=2)
    moe = MoE(config).eval().to(args.device)
    h = torch.tensor([[1., 1., -1., -1.], [1., -1., 1., -1.]], device=args.device)

    # sigmoid(log(3)) = 0.75. Знак h[:, 1] меняет местами оценки E0 и E2.
    a = math.log(3)
    moe.router.gate.weight.copy_(h.new_tensor([[0, a, 0, 0], [0, 0, 0, 0],
                                              [0, -a, 0, 0], [-2, 0, 0, 0]]))
    # PyTorch хранит по одной строке на выходной признак, down.weight имеет форму [2,4].
    # В README строку токена умножаем справа на транспонированную матрицу [4,2].
    if args.mix:
        moe.down.weight.copy_(h.new_tensor([[0.25,  0.25, -0.50, 0.25],
                                            [0.25, -0.50,  0.25, 0.50]]))
    else:
        moe.down.weight.copy_(h.new_tensor([[1, 0, 0, 0], [0, 0, 0, 1]]))
    moe.up.weight.copy_(h.new_tensor([[1, 0], [0, 1], [1, 1], [1, -1]]))

    # При z=[a,b] каждый выбранный эксперт получает gate=a и value=-b.
    # W2 направляет скаляр silu(a)*(-b) в свою координату и задаёт знак.
    for expert, direction in zip(moe.experts, [[1, 0], [0, 1], [-1, 0], [0, -1]]):
        expert.w1.weight.copy_(h.new_tensor([[1, 0], [0, -1]]))
        expert.w2.weight.copy_(h.new_tensor(direction)[:, None])
    moe.shared_expert.w1.weight.copy_(h.new_tensor([[1, 0, 0, 0], [0, 1, 0, 0]]))
    moe.shared_expert.w2.weight.copy_(h.new_tensor([[0], [0], [1], [-1]]))

    idx, w = moe.router(h)
    shared = moe.shared_expert(h)
    z = moe.down(h)
    print("h =", h)
    print("sigmoid =", moe.router.gate(h).sigmoid())
    print("top-k =", idx)
    print("weights =", w)
    print("shared(h) =", shared)
    print("down.weight.T =", moe.down.weight.T)
    # Одна и та же проекция для одного токена [1,4] и для обоих [2,4].
    print("down(h[:1]) =", moe.down(h[:1]))
    print("down(h) =", z)
    torch.testing.assert_close(moe.down(h[:1]), z[:1])
    expected_z = [[0.75, -1], [-0.75, 0.5]] if args.mix else [[1, -1], [1, -1]]
    torch.testing.assert_close(z, h.new_tensor(expected_z))
    torch.testing.assert_close(idx, idx.new_tensor([[0, 1], [2, 1]]))
    torch.testing.assert_close(w, h.new_tensor([[1.5, 1.], [1.5, 1.]]))

    # Медленная проверка по одному токену, независимо от dispatch/index_add_.
    expected = []
    for t in range(len(h)):
        print(f"\nТокен {t}")
        mixed = torch.zeros_like(z[t])
        for slot, e in enumerate(idx[t].tolist()):
            y = moe.experts[e](z[t])
            contribution = w[t, slot] * y
            print(f"  E{e}({z[t].tolist()}) = {y} × {w[t, slot].item():.3f} → {contribution}")
            mixed += contribution
        routed = moe.up(mixed)
        print("  сумма в L  =", mixed)
        print("  up(сумма)  =", routed)
        print("  shared(h)  =", shared[t])
        print("  Δx         =", routed + shared[t])
        expected.append(routed + shared[t])

    actual = moe(h[None, :, :])[0]
    torch.testing.assert_close(actual, torch.stack(expected))
    # Сравниваем с расчётом на бумаге. В обоих режимах shared даёт ±SiLU(1).
    # Для E0 и E1 первого токена берём s0 = SiLU(0.75) * 1 при --mix.
    # Для E2 и E1 второго токена берём s1 = SiLU(-0.75) * (-0.5).
    s = 1 / (1 + math.exp(-1))
    s0 = 0.75 / (1 + math.exp(-0.75)) if args.mix else s
    s1 = 0.375 / (1 + math.exp(0.75)) if args.mix else s
    manual = h.new_tensor([[1.5 * s0, s0, 2.5 * s0 + s, 0.5 * s0 - s],
                           [-1.5 * s1, s1, -0.5 * s1 - s, -2.5 * s1 + s]])
    torch.testing.assert_close(actual, manual)
    torch.testing.assert_close(moe(h[None, :1, :])[0], manual[:1])
    print("\nПроверено: MoE.forward совпадает с обоими ручными расчётами.")


if __name__ == "__main__":
    main()
