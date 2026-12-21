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
    residual_mode: str = "full"

    def __post_init__(self):
        if min(self.vocab_size, self.block_size, self.n_embd, self.n_heads, self.n_layers) <= 0:
            raise ValueError("Model dimensions must be positive")
        if self.n_embd % self.n_heads:
            raise ValueError("n_embd must be divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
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

        # Один сквозной пример: перед вторым attention есть [e, a1, f1].
        # e — входной hidden-вектор: token embedding + position embedding.
        # a1 — выход первой attention-ветви, f1 — выход первой FFN-ветви.
        # Логиты появятся только после lm_head в конце модели.
        # Для ОДНОГО токена возьмём e=[2,2], a1=[1,-1], f1=[-1,1]
        # и условный query=[0,-ln(2)] ≈ [0,-0.6931]: это просто два float.
        # ln — натуральный логарифм. Здесь он выбран только ради удобного
        # ручного счёта: в softmax exp(ln(2))=2, exp(-ln(2))=1/2,
        # поэтому дальше получатся простые дроби. Специального логарифма
        # в расчёте query нет: в модели это обычный обучаемый вектор.
        # У остальных токенов свои векторы, но операции те же. Числа ниже
        # округлены; scale RMSNorm считаем равным 1, epsilon пренебрегаем.
        # В начале обучения query нулевой; ненулевой выбран для примера.
        # В history лежат ВЫХОДЫ ВЕТВЕЙ, без накопленных x+a и без detach().

        # stack добавляет ось источников: для нашего токена получаем матрицу
        # V = [[2,2], [1,-1], [-1,1]]. Строки идут в порядке history.
        # В полном tensor это ось 0; batch, токены и признаки сохраняются.
        values = torch.stack(history, dim=0)

        # Autocast — автоматический выбор точности для отдельных операций.
        # train.py с --dtype bf16 включает внешний torch.autocast: например,
        # matmul может получить FP32 tensors, но посчитать результат в BF16.
        # Здесь локально отключаем этот выбор, чтобы scores и их нормировка
        # считались в FP32. Одного .float() для входов matmul под включённым
        # autocast недостаточно: он может снова выбрать BF16 для операции.
        # Это выбранная политика точности, а не требование формулы AttnRes
        # и не доказательство, что BF16 здесь приводит к ошибкам обучения.
        # При обычном FP32-запуске внешнего autocast и так нет.
        with torch.autocast(device_type=values.device.type, enabled=False):
            # .float() переводит элементы в FP32. Если они уже FP32,
            # преобразование ничего не меняет. В примере числа всё те же:
            # [[2,2], [1,-1], [-1,1]], теперь явно нужной точности.
            values_fp32 = values.float()

            # RMSNorm работает отдельно с каждой строкой вдоль признаков.
            # Для [2,2]: RMS=sqrt((2²+2²)/2)=2, key=[2,2]/2=[1,1].
            # Для [1,-1] и [-1,1] RMS=1, поэтому они не меняются.
            # K = [[1,1], [1,-1], [-1,1]]. Исходный V остаётся прежним!
            keys = self.norm(values_fp32)

            # @ с вектором query — dot product каждой строки K с этим Q.
            # [1,1]·[0,-ln2]  = -ln2
            # [1,-1]·[0,-ln2] = +ln2
            # [-1,1]·[0,-ln2] = -ln2
            # scores = [-0.6931, +0.6931, -0.6931]. Деления на sqrt(C) нет.
            scores = keys @ self.query.float()

            # ВОТ КОЭФФИЦИЕНТЫ ПЕРЕД ИСТОЧНИКАМИ из README: alpha_e,
            # alpha_a1, alpha_f1. Softmax = exp(score) / sum(exp(scores)).
            # exp(scores) = [1/2, 2, 1/2], сумма = 3;
            # weights = [1/6, 4/6, 1/6]. Они неотрицательны и в сумме дают 1.
            # dim=0 означает нормировку ПО ИСТОЧНИКАМ, отдельно для токена.
            # При нулевом query все scores=0, поэтому weights=[1/3,1/3,1/3].
            # Коэффициенты вычисляются заново из history при каждом вызове;
            # Обучаются query и scale RMSNorm; weights — результат вычислений.
            weights = F.softmax(scores, dim=0)

            # unsqueeze(-1) добавляет последнюю ось, не меняя сами числа:
            # [1/6,4/6,1/6] -> [[1/6],[4/6],[1/6]].
            # Broadcasting затем применит один коэффициент ко всем признакам
            # соответствующего source-вектора: alpha_e ко всему e и т.д.
            expanded_weights = weights.unsqueeze(-1)

            # ВОТ ПРИМЕНЕНИЕ КОЭФФИЦИЕНТОВ к исходным V, а не к keys:
            # * — поэлементное умножение с broadcasting. Для каждого source
            # это умножение всего вектора на его скалярный коэффициент:
            # (1/6)*[2,2]   = [ 1/3,  1/3]
            # (4/6)*[1,-1]  = [ 2/3, -2/3]
            # (1/6)*[-1,1]  = [-1/6,  1/6]
            # В отличие от @, здесь нет суммы произведений: складывать
            # взвешенные source-векторы будем отдельным sum ниже.
            weighted_values = expanded_weights * values_fp32

            # sum(dim=0) складывает строки источников, сохраняя признаки:
            # out = [1/3+2/3-1/6, 1/3-2/3+1/6] = [5/6,-1/6].
            # Это и есть alpha_e*e + alpha_a1*a1 + alpha_f1*f1.
            # Здесь нет чтения других токенов: каждый смешивает свою историю.
            out = weighted_values.sum(dim=0)

        # out уже готов для следующего attention/FFN. .to(values.dtype)
        # возвращает исходный тип: FP32 -> BF16, если values был BF16;
        # при values.dtype=FP32 остаётся FP32. Возможное округление меняет
        # точность представления [5/6,-1/6], но не роль этого вектора.
        # В нашем BF16 autocast-обучении embedding остаётся FP32, stack
        # повышает смешанные sources до FP32, поэтому здесь обычно уже FP32.
        out = out.to(values.dtype)

        # Обычные вызовы в Block.forward и TinyGPT.forward получают ТОЛЬКО
        # out: все коэффициенты уже применены в weighted_values выше.
        # return_weights=True нужен лишь для просмотра самих коэффициентов:
        #   mixed_x, coefficients = self.attn_res(history, return_weights=True)
        #   coefficients[:, b, t] — alpha для каждого источника токена (b,t).
        # Например, в нашем расчёте mixed_x=[5/6,-1/6], coefficients=[1/6,4/6,1/6].
        if return_weights:
            return out, weights
        return out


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
        # Два независимых принимающих подслоя => два Q и две RMSNorm.
        # Один общий AttnRes на весь Transformer потерял бы возможность
        # выбирать разные источники для attention и для FFN.
        self.attn_res = AttnRes(config.n_embd)
        self.ffn_res = AttnRes(config.n_embd)

    def forward(self, history):
        # Было: x = x + self.sa(self.ln1(x)). Теперь AttnRes сам собирает
        # вход из всей доступной истории; старый residual add исчезает.
        # Например, во втором блоке внутри attn_res вычисляются weights
        # [alpha_e,alpha_a1,alpha_f1], и сразу получается взвешенная сумма:
        # x = alpha_e*e + alpha_a1*a1 + alpha_f1*f1.
        # Именно out из AttnRes становится этим x. Повторно умножать его
        # на коэффициенты здесь не нужно: они УЖЕ применены внутри AttnRes.
        x = self.attn_res(history)
        a = self.sa(self.ln1(x))
        # Только здесь смешиваются token-позиции, через causal self-attention.
        # a[b,t] уже может содержать контекст позиций <=t.
        history.append(a)

        # FFN видит и только что вычисленный a. Например, в первом блоке
        # attention читает [e], а FFN читает [e,a1]. Во втором блоке
        # attention читает [e,a1,f1], FFN — [e,a1,f1,a2].
        # У ffn_res другой query: для него получатся свои коэффициенты beta,
        # и x = beta_e*e + beta_a1*a1 + beta_f1*f1 + beta_a2*a2.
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
            # Ещё один собственный набор коэффициентов применяется внутри
            # final_res ко всем источникам, включая последний FFN output.
            # Его out становится x для финальных LayerNorm и LM head ниже.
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
