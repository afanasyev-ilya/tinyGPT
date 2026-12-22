"""Character-level tinyGPT. Compare the two modes in MoE.forward."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int = 256
    n_embd: int = 384
    n_heads: int = 6
    n_layers: int = 6
    dropout: float = 0.2
    mode: str = "latent"
    latent_dim: int = 192
    expert_hidden: int = 384
    n_experts: int = 4
    top_k: int = 2

    def __post_init__(self):
        if min(self.vocab_size, self.block_size, self.n_embd, self.n_heads,
               self.n_layers, self.expert_hidden) <= 0:
            raise ValueError("Model dimensions must be positive")
        if self.n_embd % self.n_heads:
            raise ValueError("n_embd must be divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.mode not in ("standard", "latent"):
            raise ValueError("mode must be standard or latent")
        if self.mode == "latent" and not 0 < self.latent_dim < self.n_embd:
            raise ValueError("Use 0 < latent_dim < n_embd for LatentMoE")
        if not 1 <= self.top_k <= self.n_experts:
            raise ValueError("Use 1 <= top_k <= n_experts")


class Expert(nn.Module):
    """SwiGLU из ../moe/moe.py. Меняется ширина входа и выхода, внутри всегда I."""

    def __init__(self, width, expert_hidden):
        super().__init__()
        self.w1 = nn.Linear(width, 2 * expert_hidden, bias=False)
        self.w2 = nn.Linear(expert_hidden, width, bias=False)

    def forward(self, x):
        # Пример из toy.py --mix. У E0 один токен, L=2, I=1.
        # x = [[0.75, -1]], w1.weight = [[1, 0], [0, -1]].
        # x @ w1.weight.T = [[0.75, 1]]. chunk делит последнюю ось пополам.
        # gate = [[0.75]], value = [[1]]. Этот gate управляет каналом SwiGLU.
        # Выбор экспертов уже сделал Router по полному h.
        gate, value = self.w1(x).chunk(2, dim=-1)  # два (n_e, I)
        # silu(0.75) * 1 ≈ 0.5094. У E0 w2.weight = [[1], [0]],
        # у E1 — [[0], [1]]. Из одного z получаются разные ответы
        # E0(z) = [0.5094, 0] и E1(z) = [0, 0.5094].
        return self.w2(F.silu(gate) * value)       # (n_e, width)


class Router(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.n_embd, config.n_experts, bias=False)
        self.top_k = config.top_k
        self.register_buffer("bias", torch.zeros(config.n_experts))
        self.register_buffer("load", torch.zeros(config.n_experts), persistent=False)

    def forward(self, h):
        # Одна строка на токен, один столбец scores на routed-эксперта.
        # В обоих примерах toy.py роутер видит все C=4 признака.
        # h = [[1,  1, -1, -1],       gate.weight.T = [[0, 0,  0, -2],
        #      [1, -1,  1, -1]]                        [a, 0, -a,  0],
        #                                              [0, 0,  0,  0],
        # a = ln(3)                                    [0, 0,  0,  0]]
        # h @ gate.weight.T = [[ a, 0, -a, -2], [-a, 0, a, -2]].
        # sigmoid(a)=0.75, sigmoid(-a)=0.25. Второй признак меняет знак,
        # поэтому у токена 1 оценки E0 и E2 меняются местами.
        scores = self.gate(h).float().sigmoid()                  # (N, E)
        #              E0    E1    E2    E3
        # scores = [[0.75, 0.50, 0.25, 0.119],   bias = [0, 0, 0, 0]
        #           [0.25, 0.50, 0.75, 0.119]]
        # topk выбирает k=2 столбца В КАЖДОЙ строке. Shared сюда не входит.
        idx = (scores + self.bias).topk(self.top_k, dim=-1).indices
        # idx = [[0, 1], [2, 1]]. gather берёт исходные оценки без bias.
        # Например, для токена 1 берём scores[1, 2] и scores[1, 1].
        w = scores.gather(1, idx)
        # Обе строки [0.75, 0.50] делим на 1.25 и умножаем на 2.5.
        # w = [[1.5, 1.0], [1.5, 1.0]]. Первые 1.5 относятся к E0, вторые к E2.
        w = 2.5 * w / w.sum(dim=1, keepdim=True).clamp_min(1e-20)
        if self.training:
            # Для тех же idx получили бы ids=[0,1,2,1], load=[1,2,1,0].
            # update_bias затем понизит поправку E1 и повысит поправку E3.
            ids = idx.flatten()
            self.load.zero_().scatter_add_(0, ids, torch.ones_like(ids, dtype=self.load.dtype))
        return idx, w

    @torch.no_grad()
    def update_bias(self, gamma=0.001):
        # Один раз после optimizer.step(). Во время генерации bias заморожен.
        self.bias.add_(gamma * (self.load.mean() - self.load).sign())


class MoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        C, I = config.n_embd, config.expert_hidden
        self.shared_expert = Expert(C, I)
        latent = config.mode == "latent"
        L = config.latent_dim if latent else C
        # Отдельный поток случайных чисел для весов переменного размера.
        # Так при одном seed общие слои следующих блоков совпадут в обоих режимах.
        seed = torch.randint(2**31, ()).item()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.router = Router(config)
            self.down = nn.Linear(C, L, bias=False) if latent else nn.Identity()
            self.experts = nn.ModuleList([Expert(L, I) for _ in range(config.n_experts)])
            self.up = nn.Linear(L, C, bias=False) if latent else nn.Identity()

    def forward(self, h):
        # Сквозной пример из README, запускается командой python3 toy.py --mix.
        # B=1, T=2, C=4, L=2. Снимаем ось батча, порядок токенов сохраняется.
        # h = [[1,  1, -1, -1],   токен 0
        #      [1, -1,  1, -1]]   токен 1
        B, T, C = h.shape
        h = h.reshape(B * T, C)             # N = B*T строк, каждая — один токен

        # 1. Кто получит токен? У токена 0 это E0 и E1, у токена 1 — E2 и E1.
        # idx = [[0, 1], [2, 1]], w = [[1.5, 1.0], [1.5, 1.0]].
        idx, w = self.router(h)             # (N, k), (N, k) по полному h

        # 2. Shared обрабатывает обе строки без top-k. В toy у него gate=h[:, 0],
        # value=h[:, 1]. Отсюда s = silu(1) * (+1 или -1), w2 даёт [0,0,s,-s].
        # shared ≈ [[0, 0,  0.7311, -0.7311],
        #           [0, 0, -0.7311,  0.7311]]
        shared = self.shared_expert(h)      # (N, C), все токены

        # 3. Что отправим? Один раз умножаем h на общую матрицу down.weight.T.
        # Шаги 1–3 читают один и тот же h. Ни один из них не зависит от двух других.
        #                 [2,4]        @          [4,2]         =       [2,2]
        #                                     [[ 0.25,  0.25],
        #      [[1,  1, -1, -1],               [ 0.25, -0.50],       [[ 0.75, -1.0],
        #       [1, -1,  1, -1]]               [-0.50,  0.25],        [-0.75,  0.5]]
        #                                      [ 0.25,  0.50]]
        # z[0, 0] = 1*0.25 + 1*0.25 + (-1)*(-0.50) + (-1)*0.25 = 0.75.
        # Без --mix down оставляет только первый и последний признаки.
        # Тогда обе строки z равны [1, -1], но idx и shared остаются прежними.
        z = self.down(h)                    # (N, L), в standard z = h
        mixed = torch.zeros_like(z, dtype=h.dtype)  # FP32 при BF16 autocast
        for e, expert in enumerate(self.experts):
            # 4. Dispatch. nonzero возвращает координаты совпадений в idx.
            # e    token_ids   slot      вход эксперта
            # 0      [0]       [0]       [[ 0.75, -1.0]]
            # 1      [0, 1]    [1, 1]    [[ 0.75, -1.0], [-0.75, 0.5]]
            # 2      [1]       [0]       [[-0.75,  0.5]]
            # 3      []        []        пропускаем
            token_ids, slot = (idx == e).nonzero(as_tuple=True)
            if token_ids.numel() == 0:
                continue
            y = expert(z[token_ids])        # (n_e, L) -> (n_e, I) -> (n_e, L)
            # 5. Combine. Для E1 берём w[0,1] и w[1,1]. None добавляет ось,
            # чтобы один вес умножал все L координат соответствующей строки.
            # weight = [[1.0], [1.0]], y ≈ [[0, 0.5094], [0, 0.1203]].
            weight = w[token_ids, slot, None]
            # index_add_ прибавляет вклады к строкам исходных токенов.
            # После E0   mixed ≈ [[0.7641, 0],      [ 0,      0]]
            # После E1           [[0.7641, 0.5094], [ 0,      0.1203]]
            # После E2           [[0.7641, 0.5094], [-0.1805, 0.1203]]
            mixed.index_add_(0, token_ids, (weight * y).to(mixed.dtype))

        # 6. Одна up на сумму. В toy [a,b] @ up.weight.T = [a,b,a+b,a-b].
        # routed[0] ≈ [0.7641, 0.5094, 1.2735,  0.2547]
        # shared[0] ≈ [0,      0,      0.7311, -0.7311]
        # Δx[0]     ≈ [0.7641, 0.5094, 2.0045, -0.4764] (округляем в конце).
        # Возвращаем обе оси B,T. Residual x прибавляет сам Block.forward.
        routed = self.up(mixed)             # (N, C)
        return (shared + routed).view(B, T, C)


class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_size = config.n_embd // config.n_heads
        self.dropout = config.dropout
        self.key = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.query = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.value = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.out_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = [proj(x).view(B, T, self.n_heads, self.head_size).transpose(1, 2)
                   for proj in (self.query, self.key, self.value)]
        scores = q @ k.transpose(-2, -1) * self.head_size ** -0.5
        causal = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()
        weights = scores.masked_fill(~causal, float("-inf")).softmax(dim=-1)
        weights = F.dropout(weights, p=self.dropout, training=self.training)
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_dropout(self.proj(out))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.sa = MultiHeadAttention(config)
        self.moe = MoE(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        h = self.ln2(x)
        return x + self.moe(h)              # residual остаётся ширины C


class TinyGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if not 0 < T <= self.config.block_size:
            raise ValueError("Sequence length must be in [1, block_size]")
        pos = torch.arange(T, device=idx.device)
        x = self.token_embedding_table(idx) + self.position_embedding_table(pos)
        for block in self.blocks:
            x = block(x)

        logits = self.lm_head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(
            logits.reshape(B * T, -1), targets.reshape(B * T)
        )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        if temperature <= 0 or max_new_tokens < 0:
            raise ValueError("temperature must be positive; max_new_tokens must be nonnegative")
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                logits, _ = self(idx[:, -self.config.block_size:])
                probs = F.softmax(logits[:, -1, :].float() / temperature, dim=-1)
                idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
        finally:
            self.train(was_training)
        return idx
