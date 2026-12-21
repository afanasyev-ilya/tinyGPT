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

    # Сквозной пример из toy.py. Один запрос "in the", последний символ 'e'.
    # B=1, T=6, hidden size C=4, по одному числу в строке таблицы (head_dim=1).
    # Длины 2, 3, 4 × две хеш-головы дают 6 таблиц. У маленькой модели
    # memory_dim=6×1=6, у модели из эксперимента на B200 — 6×16=96.
    # ID и адреса настоящие. Веса и вход x подобраны для ручного счёта.
    # У RMSNorm scale=1, при округлении ниже пренебрегаем epsilon.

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
        # 1. Какие строки читать? Смотрим на ID текущего и предыдущих символов.
        # idx[0] = [47, 52, 1, 58, 46, 43]  →  'i', 'n', ' ', 't', 'h', 'e'.
        # Столбец t=5 начинаем с 43 * multipliers[0]. Остальные пять
        # столбцов считаются одновременно, в каждом свой текущий символ.
        idx = idx.long()
        mixed = idx * self.multipliers[0]
        rows = []
        for n in range(2, self.max_ngram + 1):
            lag = n - 1
            # previous[b,t] должен содержать ID с позиции t-lag. Что взять
            # перед первой 'i'? Там текста ещё нет. Подставляем PAD=65,
            # вне словаря 0..64. Пробел — настоящий символ с ID 1.
            # F.pad добавляет lag чисел слева, срез оставляет первые T:
            # idx             [47, 52,  1, 58, 46, 43]
            # previous, lag=1 [65, 47, 52,  1, 58, 46]
            # previous, lag=2 [65, 65, 47, 52,  1, 58]
            # previous, lag=3 [65, 65, 65, 47, 52,  1]
            # Читаем столбец снизу вверх. На t=0 получаем [65,65,65,47],
            # на t=5 — [1,58,46,43] (' the'). Сам idx остаётся длины 6.
            previous = F.pad(idx, (lag, 0), value=self.pad_id)[:, :idx.size(1)]
            # Для 'he' при n=2: (43 * 73_856_093) ^ (46 * 19_349_663)
            # = 2_286_327_565. ^ означает побитовый XOR. При n=3 к этому
            # результату через XOR добавится вклад 't', при n=4 — пробела.
            mixed = mixed ^ (previous * self.multipliers[lag])
            # Один mixed, два разных размера таблиц. Для 'he' остатки
            # от деления на 4099 и 4111 дают номера строк 3741 и 3137.
            for size in self.sizes[n - 2]:
                rows.append(mixed % size)
        # rows[0,5] = [3741, 3137, 2817, 57, 2952, 2851] — целые адреса.
        return torch.stack(rows, dim=-1)  # (B,T,6) при N=4

    def lookup(self, rows):
        # 2. Что лежит по этим адресам? rows[..., i] имеет форму (1,6)
        # и выбирает по одной строке таблицы i на каждую позицию текста.
        # Для 'e' читаем по две строки для 'he', 'the', ' the':
        # таблица      0     1     2    3     4     5
        # адрес     3741  3137  2817   57  2952  2851
        # содержимое [1]   [2]   [0]  [3]  [-1]   [1]
        # При обучении градиент меняет содержимое, хеш остаётся фиксированным.
        parts = [table(rows[..., i]) for i, table in enumerate(self.tables)]
        # cat склеивает 6 тензоров (1,6,1) по признакам → (1,6,6).
        # memory[0,5] = [1,2,0,3,-1,1]. Совпадение формы с rows случайно:
        # при head_dim=16 те же адреса дают memory формы (1,6,96).
        return torch.cat(parts, dim=-1)

    def gate(self, x, memory):
        # 3. Сколько памяти добавить? Первый блок уже обработал префикс.
        # У 'in the' и 'of the' на 'e' одинаковая memory, а x может отличаться.
        # В примере x[0,5]=[1,-1,1,-1], RMS=sqrt((1+1+1+1)/4)=1.
        # После RMSNorm query остаётся [1,-1,1,-1]. Отдельной Wq здесь нет.
        query = self.query_norm(x)
        # Wk имеет форму (4,6). В toy.py каждая строка Wk берёт первую
        # координату memory. Получаем [1,1,1,1], после RMSNorm тот же key.
        key = self.key_norm(self.key(memory))
        # query и key имеют форму (1,6,4). Для 'e' поэлементное произведение
        # даёт [1,-1,1,-1]. Складываем только признаки этой позиции:
        # score = (1-1+1-1)/sqrt(4) = 0. keepdim сохраняет ось длины 1.
        score = (query * key).sum(dim=-1, keepdim=True) / math.sqrt(x.size(-1))
        # sigmoid(0)=0.5. Если бы query был [1,1,1,1] при том же key,
        # получили бы sigmoid(4/2) ≈ 0.881 при тех же прочитанных строках.
        return torch.sigmoid(score)  # (B,T,1)

    def forward(self, x, memory):
        # 4. Wv (4,6) преобразует те же 6 чисел памяти в 4 признака.
        # В toy.py при a=memory[...,1], b=memory[...,2] эта матрица даёт
        # [a+b, a-b, -a+b, -a-b]. На 'e' имеем a=2, b=0, V=[2,2,-2,-2].
        # Broadcasting: (1,6,1) * (1,6,4) → (1,6,4). Один gate на токен.
        # u[0,5] = 0.5 * [2,2,-2,-2] = [1,1,-1,-1].
        u = self.gate(x, memory) * self.value(memory)  # (B,T,C)
        # 5. Сначала RMSNorm по C, затем меняем оси для Conv1d:
        # (B,T,C)=(1,6,4) → (B,C,T)=(1,4,6). У 'n' в toy.py a=0, b=2
        # и gate=0.5, поэтому после нормировки вектор 'n' равен [1,-1,1,-1].
        z = self.conv_norm(u).transpose(1, 2)
        # Ядро 4 с шагом между отсчётами 4 читает t-12, t-8, t-4, t.
        # Для 'e' это -7, -3, 1, 5. Слева добавляем 12 НУЛЕВЫХ векторов
        # признаков. PAD=65 был нужен только при хешировании целых ID.
        left = (self.conv.kernel_size[0] - 1) * self.max_ngram
        # (1,4,18) → Conv1d → (1,4,6) → transpose → (1,6,4).
        # groups=C означает отдельный фильтр на канал. Для ручного счёта
        # зададим каждому одинаковые веса [0.1,0.2,0.5,0.5]. На 'e':
        # z = 0.1*0 + 0.2*0 + 0.5*[1,-1,1,-1] + 0.5*[1,1,-1,-1]
        #   = [1,0,0,-1]. Первые два слагаемых исчезли из-за левого края.
        z = self.conv(F.pad(z, (left, 0))).transpose(1, 2)
        # SiLU(z)=z*sigmoid(z) ≈ [0.731,0,0,-0.269].
        # Возвращаем Δx = u + SiLU(z) ≈ [1.731,1,-1,-1.269].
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

        # Для "in the" idx имеет форму (1,6). ID достаточно для чтения
        # памяти. Здесь таблицы на том же устройстве, что и модель.
        if self.engram is not None:
            rows = self.engram.addresses(idx)
            memory = self.engram.lookup(rows)

        pos = torch.arange(T, device=idx.device)
        x = self.token_embedding_table(idx) + self.position_embedding_table(pos)
        for i, block in enumerate(self.blocks):
            if self.engram is not None and i == self.config.engram_layer:
                # По умолчанию i=1. В примере берём x на выходе блока 0:
                # x[0,5] + Δx[0,5] = [1,-1,1,-1] + [1.731,1,-1,-1.269]
                #                  ≈ [2.731,0,0,-2.269]. Форма (1,6,4).
                x = x + self.engram(x, memory)
            # Уже обновлённый x идёт в обычные attention и FFN блока 1.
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
