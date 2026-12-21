import math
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
    mode: str = "engram"
    engram_layer: int = 1  # с нуля, перед attention второго блока
    max_ngram: int = 4
    head_dim: int = 16     # размер одной строки памяти

    def __post_init__(self):
        if min(self.vocab_size, self.block_size, self.n_embd, self.n_heads, self.n_layers) <= 0:
            raise ValueError("Model dimensions must be positive")
        if self.n_embd % self.n_heads:
            raise ValueError("n_embd must be divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.mode not in ("standard", "engram"):
            raise ValueError("mode must be standard or engram")
        if self.mode == "engram" and not 0 <= self.engram_layer < self.n_layers:
            raise ValueError("engram_layer must be a zero-based block index")
        if self.max_ngram not in (2, 3, 4) or self.head_dim <= 0:
            raise ValueError("Use max_ngram in {2, 3, 4} and positive head_dim")


class Engram(nn.Module):
    """Одна ветвь памяти. lookup зависит только от ID, gate ещё и от hidden state."""

    # Для каждого порядка n берём две головы с разными простыми размерами.
    # У каждой головы собственная nn.Embedding. С attention heads они не связаны.
    sizes = ((4099, 4111), (4127, 4129), (4133, 4139))
    multipliers = (73_856_093, 19_349_663, 83_492_791, 2_654_435_761)

    def __init__(self, config):
        super().__init__()
        self.max_ngram = config.max_ngram
        self.pad_id = config.vocab_size  # ID вне словаря, только для хеша
        self.tables = nn.ModuleList(
            nn.Embedding(size, config.head_dim)
            for pair in self.sizes[:self.max_ngram - 1] for size in pair
        )
        memory_dim = len(self.tables) * config.head_dim
        C = config.n_embd
        self.key = nn.Linear(memory_dim, C, bias=False)
        self.value = nn.Linear(memory_dim, C, bias=False)
        self.query_norm = nn.RMSNorm(C, eps=1e-6)
        self.key_norm = nn.RMSNorm(C, eps=1e-6)
        self.conv_norm = nn.RMSNorm(C, eps=1e-6)
        self.conv = nn.Conv1d(C, C, kernel_size=4, dilation=self.max_ngram,
                              groups=C, bias=False)

    def addresses(self, idx):
        # idx: (B,T). В каждой строке свой левый край. Ничего из будущего.
        # На последней 'e' в 'in the' начинаем с ID('e'), затем добавляем
        # 'h', 't', ' '. Для соседних позиций всё считается одновременно.
        idx = idx.long()
        mixed = idx * self.multipliers[0]
        rows = []
        for n in range(2, self.max_ngram + 1):
            lag = n - 1
            previous = F.pad(idx, (lag, 0), value=self.pad_id)[:, :idx.size(1)]
            # ^ — побитовый XOR. У каждого расстояния свой множитель,
            # чтобы порядок символов влиял на результат.
            mixed = mixed ^ (previous * self.multipliers[lag])
            for size in self.sizes[n - 2]:
                rows.append(mixed % size)
        return torch.stack(rows, dim=-1)  # (B,T,6) при N=4

    def lookup(self, rows):
        # Порядок строк для 'in the': he₀, he₁, the₀, the₁, ' the'₀, ' the'₁.
        # Каждый table(...) возвращает (B,T,16). Получаем (B,T,96).
        parts = [table(rows[..., i]) for i, table in enumerate(self.tables)]
        return torch.cat(parts, dim=-1)

    def gate(self, x, memory):
        # После первого блока x уже зависит от всего доступного префикса.
        # Для 'in the' и 'of the' у последней 'e' key одинаковый, query может
        # отличаться. Считаем один dot product на позицию, без матрицы T x T.
        query = self.query_norm(x)
        key = self.key_norm(self.key(memory))
        score = (query * key).sum(dim=-1, keepdim=True) / math.sqrt(x.size(-1))
        return torch.sigmoid(score)  # (B,T,1)

    def forward(self, x, memory):
        # Один коэффициент умножает все C координат value на этой позиции.
        u = self.gate(x, memory) * self.value(memory)  # (B,T,C)
        # Conv1d ждёт (B,C,T). При N=4 читает t-12, t-8, t-4 и t
        # отдельно в каждом канале. Слева дополняем нулями, справа не нужно.
        z = self.conv_norm(u).transpose(1, 2)
        left = (self.conv.kernel_size[0] - 1) * self.max_ngram
        z = self.conv(F.pad(z, (left, 0))).transpose(1, 2)
        return u + F.silu(z)  # только вклад Engram, без самого x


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
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        # Создаём память последней, чтобы при том же seed общие веса совпали.
        self.engram = Engram(config) if config.mode == "engram" else None

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if not 0 < T <= self.config.block_size:
            raise ValueError("Sequence length must be in [1, block_size]")

        # Адреса и сами строки доступны ещё до первого Transformer-блока.
        # Этот PyTorch lookup синхронный по порядку операций, без CPU offload.
        if self.engram is not None:
            rows = self.engram.addresses(idx)
            memory = self.engram.lookup(rows)

        pos = torch.arange(T, device=idx.device)
        x = self.token_embedding_table(idx) + self.position_embedding_table(pos)
        for i, block in enumerate(self.blocks):
            if self.engram is not None and i == self.config.engram_layer:
                x = x + self.engram(x, memory)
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
