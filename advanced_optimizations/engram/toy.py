"""Числа из комментариев model.py. Запуск на CPU без обучения и checkpoint."""

import torch

from model import Engram, ModelConfig


@torch.no_grad()
def main():
    layer = Engram(ModelConfig(vocab_size=65, n_embd=4, n_heads=2, head_dim=1)).eval()
    idx = torch.tensor([[47, 52, 1, 58, 46, 43]])  # "in the"
    rows = layer.addresses(idx)

    # Задаём содержимое выбранных строк. При t=5 свёртке нужны 'n' и 'e'.
    memory_n = [1, 0, 2, 0, 0, 0]
    memory_e = [1, 2, 0, 3, -1, 1]
    for i, table in enumerate(layer.tables):
        table.weight.zero_()
        table.weight[rows[0, 1, i], 0] = memory_n[i]
        table.weight[rows[0, 5, i], 0] = memory_e[i]
    memory = layer.lookup(rows)

    # Заменяем выход первого блока заданным x и выбираем простые веса.
    # Все вычисления Engram выполняет тот же модуль, что и при обучении.
    x = torch.tensor([1., -1., 1., -1.]).repeat(1, 6, 1)
    layer.key.weight.zero_()
    layer.key.weight[:, 0] = 1
    layer.value.weight.zero_()
    layer.value.weight[:, 1] = torch.tensor([1, 1, -1, -1])
    layer.value.weight[:, 2] = torch.tensor([1, -1, 1, -1])
    layer.conv.weight[:] = torch.tensor([0.1, 0.2, 0.5, 0.5])

    gate = layer.gate(x, memory)
    value = layer.value(memory)
    u = gate * value
    delta = layer(x, memory)

    print("Вход 'in the'  ", idx.tolist())
    print("Адреса для 'i' с PAD слева", rows[0, 0].tolist())
    print("Последняя 'e'     shape       значения на позиции t=5")
    for name, tensor in [
        ("rows", rows), ("memory", memory), ("x", x),
        ("query", layer.query_norm(x)), ("key", layer.key_norm(layer.key(memory))),
        ("gate", gate), ("value", value), ("u", u),
        ("SiLU(conv)", delta - u), ("Δx", delta), ("x + Δx", x + delta),
    ]:
        numbers = [round(v, 4) for v in tensor[0, 5].tolist()]
        print(f"{name:16} {str(tuple(tensor.shape)):12} {numbers}")


if __name__ == "__main__":
    main()
