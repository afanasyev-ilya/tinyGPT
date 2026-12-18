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
    attention_backend: str = "sdpa"
    residual_mode: str = "full"

    def __post_init__(self):
        if min(self.vocab_size, self.block_size, self.n_embd, self.n_heads, self.n_layers) <= 0:
            raise ValueError("Model dimensions must be positive")
        if self.n_embd % self.n_heads:
            raise ValueError("n_embd must be divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.attention_backend not in ("manual", "sdpa"):
            raise ValueError("attention_backend must be manual or sdpa")
        if self.residual_mode not in ("full", "standard"):
            raise ValueError("residual_mode must be full or standard")


class AttnRes(nn.Module):
    """Full Attention Residuals: attention по глубине отдельно для каждого токена."""

    def __init__(self, n_embd):
        super().__init__()
        # Это pseudo-query Q формы (C,), а не матрица Wq и не query текущего
        # токена. У каждого принимающего подслоя свой экземпляр AttnRes и Q.
        # Внутри одного экземпляра Q общий для всех B и T. Токены всё равно
        # получат разные веса: их keys содержат разные признаки.
        self.query = nn.Parameter(torch.zeros(n_embd))
        # Нормируем только keys, отдельно вдоль C у каждого (l,b,t).
        # Values остаются исходными выходами ветвей, с их исходным масштабом.
        # Эта RMSNorm имеет собственный обучаемый scale gamma и не заменяет
        # pre-LayerNorm перед attention/FFN из исходного tinyGPT.
        self.norm = nn.RMSNorm(n_embd, eps=1e-6)

    def forward(self, history, return_weights=False):
        if not history:
            raise ValueError("AttnRes needs at least the embedding source")

        # history = [e, a1, f1, a2, f2, ...], каждый tensor: (B,T,C).
        # Здесь лежат ВЫХОДЫ ВЕТВЕЙ. Ни x+a, ни уже смешанный AttnRes output
        # сюда не добавляются: иначе старые вклады многократно дублировались бы.
        # Ничего не detach(): loss должен обучать и selector, и все источники.
        values = torch.stack(history, dim=0)  # (L,B,T,C)

        # Для примера перед третьим attention: L=5, B=32, T=8, C=32.
        # values[:,0,3,:] — пять векторов одного токена, shape (5,32).
        # AttnRes смешивает только эти пять векторов, никогда соседние токены.
        # Отключаем autocast именно здесь: RMS, scores и softmax считаются
        # в FP32 даже при BF16 GEMM в остальной модели. Это учебный, наивный
        # вариант с явными stack/keys/weighted values, без fused kernels.
        with torch.autocast(device_type=values.device.type, enabled=False):
            keys = self.norm(values.float())  # (L,B,T,C)
            scores = keys @ self.query.float()  # (L,B,T)
            # scores[l,b,t] = sum_c keys[l,b,t,c] * query[c].
            # Здесь нет деления на sqrt(C): это формула AttnRes с learned Q.
            # При Q=0 scores=0, и веса всех L источников равны 1/L.
            # Начинаем со среднего, а не суммы. После pre-norm их масштабы
            # близки по эффекту, но epsilon не позволяет обещать тождество.
            weights = F.softmax(scores, dim=0)
            # dim=0 — глубина L! По B/T softmax не идёт. Маска будущих
            # токенов тут не нужна: history уже содержит только прошлые ветви,
            # а чтения других token-позиций в этой операции вообще нет.
            out = (weights.unsqueeze(-1) * values.float()).sum(dim=0)

        # out[b,t,:] = sum_l weights[l,b,t] * values[l,b,t,:].
        # Например, Q=[1,0], keys для токена A: [[1,1],[-1,1]],
        # для токена B: [[-1,1],[1,1]]. Одинаковый Q даёт соответственно
        # веса [0.881,0.119] и [0.119,0.881]: выбор зависит от token content.
        out = out.to(values.dtype)
        return (out, weights) if return_weights else out


class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_size = config.n_embd // config.n_heads
        self.backend = config.attention_backend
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
        if self.backend == "sdpa":
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.dropout if self.training else 0.0,
            )
        else:
            scores = q @ k.transpose(-2, -1) * self.head_size ** -0.5
            causal = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()
            weights = scores.masked_fill(~causal, float("-inf")).softmax(dim=-1)
            weights = F.dropout(weights, p=self.dropout, training=self.training)
            out = weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.ReLU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.sa = MultiHeadAttention(config)
        self.ffwd = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
        # Два независимых принимающих подслоя => два Q и две RMSNorm.
        # Один общий AttnRes на весь Transformer потерял бы возможность
        # выбирать разные источники для attention и для FFN.
        self.attn_res = AttnRes(config.n_embd)
        self.ffn_res = AttnRes(config.n_embd)

    def forward(self, history):
        # Было: x = x + self.sa(self.ln1(x)). Теперь AttnRes сам собирает
        # вход из всей доступной истории; старый residual add исчезает.
        x = self.attn_res(history)
        a = self.sa(self.ln1(x))
        # Только здесь смешиваются token-позиции, через causal self-attention.
        # a[b,t] уже может содержать контекст позиций <=t.
        history.append(a)

        # FFN видит и только что вычисленный a. Например, в первом блоке
        # attention читает [e], а FFN читает [e,a1]. Во втором блоке
        # attention читает [e,a1,f1], FFN — [e,a1,f1,a2].
        x = self.ffn_res(history)
        f = self.ffwd(self.ln2(x))
        history.append(f)
        return history


class StandardBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.sa = MultiHeadAttention(config)
        self.ffwd = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        # Sequential передавал бы только один накопленный x. ModuleList
        # позволяет явно передавать растущий Python list отдельных источников.
        block_type = Block if config.residual_mode == "full" else StandardBlock
        self.blocks = nn.ModuleList([block_type(config) for _ in range(config.n_layers)])
        # Последний FFN только добавил свой output в history. Финальный
        # selector собирает ВСЕ 2*n_layers+1 источников перед ln_f / LM head,
        # включая этот последний FFN. У него также собственный query.
        self.final_res = AttnRes(config.n_embd) if config.residual_mode == "full" else None
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if not 0 < T <= self.config.block_size:
            raise ValueError("Sequence length must be in [1, block_size]")
        pos = torch.arange(T, device=idx.device)
        e = self.token_embedding_table(idx) + self.position_embedding_table(pos)
        # История живёт только внутри одного forward. Это история ГЛУБИНЫ,
        # не KV cache по времени; между запросами или шагами её не храним.
        if self.config.residual_mode == "full":
            history = [e]
            for block in self.blocks:
                history = block(history)
            x = self.final_res(history)
        else:
            x = e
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
