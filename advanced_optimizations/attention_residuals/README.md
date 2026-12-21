# Full Attention Residuals в tinyGPT

Полная посимвольная language model на основе
[`mha_ff_head_mix_plus_layernorm.py`](../mha/mha_ff_head_mix_plus_layernorm.py).
Здесь меняется передача информации **между глубинами**, а causal self-attention,
FFN с ReLU, learned positional embeddings и pre-LayerNorm сохраняются.
Параметры обучения по умолчанию ближе к `tinyGPT_train/tinyGPT.py`:
6 Transformer-блоков, `C=384`, 6 heads, контекст 256, batch 64, dropout 0.2.

Реализован **Full AttnRes** и обычный residual baseline для сравнения. У авторов есть также Block AttnRes,
который сокращает число хранимых источников; его здесь не реализуем.
Источники: [статья Attention Residuals](https://arxiv.org/abs/2603.15031),
[официальный репозиторий MoonshotAI](https://github.com/MoonshotAI/Attention-Residuals).
Это учебная адаптация к tinyGPT, а не воспроизведение их больших экспериментов.

## От residual-суммы к выбору источников

В исходном `Block.forward`:

```python
x = x + self.sa(self.ln1(x))
x = x + self.ffwd(self.ln2(x))
```

Раскроем поток трёх блоков. `e` — сумма token и position embeddings,
`ai` и `fi` — непосредственные выходы attention и FFN соответствующего блока:

```text
x_final = e + a1 + f1 + a2 + f2 + a3 + f3
```

Каждый прямой вклад складывается с коэффициентом 1. Сами ветви при этом
по-прежнему зависят от предыдущих результатов; это не независимые вычисления.
В Full AttnRes каждый следующий подслой сначала выбирает смесь источников:

```python
V = torch.stack(history, dim=0)       # (L,B,T,C)
K = rmsnorm(V)                       # (L,B,T,C), только ключи
scores = K @ learned_query           # (L,B,T), query: (C,)
weights = scores.softmax(dim=0)      # по глубине L
x = (weights[..., None] * V).sum(0)   # (B,T,C), исходные values
```

В коде это [`AttnRes.forward`](model.py). Для каждого принимающего подслоя
создаются собственные `query` и RMSNorm с обучаемым scale. Дополнительных
Q/K/V матриц у AttnRes нет. Масштабирования `1/sqrt(C)` тоже нет.

**`weights` — это коэффициенты перед предыдущими источниками из формулы.**
Например, перед вторым attention история равна `[e,a1,f1]`:

```text
weights = [alpha_e, alpha_a1, alpha_f1]
out = alpha_e*e + alpha_a1*a1 + alpha_f1*f1
```

Они применяются **внутри `AttnRes.forward`**, при умножении `expanded_weights`
на `values_fp32`. Затем сумма возвращается как `out`. Поэтому строка
`x = self.attn_res(history)` в `Block` уже получает готовую смесь;
`self.sa(self.ln1(x))` обрабатывает её. Повторно применять коэффициенты в `Block`
не требуется. У следующего `ffn_res` свой query и свои коэффициенты, условно beta.
Для каждого токена эти коэффициенты вычисляются заново; это не фиксированные
скалярные параметры на слои. Они также отличаются от scale RMSNorm:
scale изменяет признаки ключей, а `weights` выбирают вклад источников.

В обычном forward возвращается только `out`. Необязательный аргумент нужен
для просмотра коэффициентов, например при чтении поведения одного блока:

```python
x, coefficients = block.attn_res(history, return_weights=True)
# coefficients[:, b, t] — коэффициенты перед sources токена (b,t).
# Они уже применены при вычислении x.
```

После смешивания идут прежние LayerNorm и вычислительная ветвь:

```python
x = self.attn_res(history)
a = self.sa(self.ln1(x))
history.append(a)
x = self.ffn_res(history)
f = self.ffwd(self.ln2(x))
history.append(f)
```

В историю добавляются **только выходы ветвей**. Добавлять `x+a` или выход
самого AttnRes означало бы повторно включать уже смешанные старые вклады.
`detach()` здесь нет: градиенты проходят ко всем источникам.

| Получатель | Доступные источники |
|---|---|
| Attention 1 | `e` |
| FFN 1 | `e, a1` |
| Attention 2 | `e, a1, f1` |
| FFN 2 | `e, a1, f1, a2` |
| Attention 3 | `e, a1, f1, a2, f2` |
| FFN 3 | `e, a1, f1, a2, f2, a3` |
| Final LayerNorm / LM head | `e, a1, f1, a2, f2, a3, f3` |

Последняя строка — отдельный `final_res` со своим query. Без него последний
FFN только пополнил бы список, а его результат не попал бы в LM head.
Для `N` Transformer-блоков получается `2N+1` selectors. У первого только
один источник, поэтому его вес всегда 1, а градиент query равен нулю.

`query` инициализируется нулями: в начале `softmax(0) = 1/L` и получаем
**среднее**, не residual-сумму. Последующая pre-norm уменьшает различие
масштабов среднего и суммы, но из-за epsilon это не точное тождество
исходной модели. Затем queries обучаются и веса расходятся.

## Как один query выбирает разные слои для разных токенов

Перед третьим attention при `B=32, T=8, C=32`:

```text
V:             (5,32,8,32)
V[:,0,3,:]:    (5,32)       пять источников токена t=3 запроса b=0
Q:             (32,)        общий для всех токенов этого получателя
scores[:,0,3]: (5,)         пять оценок именно этого токена
```

`scores[l,b,t] = sum_c K[l,b,t,c] * Q[c]`. Q общий, но `K[l,b,t]` разные.
Если представить историю таблицей «слои × токены», обычный self-attention
работает по строкам, а AttnRes — по столбцам.

Например, `Q=[1,0]`, scale RMSNorm равен 1 и epsilon пренебрежимо мал:

| Источник | Токен «Мама» | Токен «мыла» |
|---|---|---|
| 1 | `[1,1]` | `[-1,1]` |
| 2 | `[-1,1]` | `[1,1]` |
| Scores | `[1,-1]` | `[-1,1]` |
| Веса | `[0.881,0.119]` | `[0.119,0.881]` |

Ни token ID, ни номер позиции отдельно в AttnRes не передаются:
выбор определяется признаками в hidden vectors. Между токенами он не
смешивает информацию. Это делает обычный causal `self.sa`, поэтому выходы
его ветвей уже несут контекст предыдущих токенов.

Сквозной пример в комментариях `AttnRes.forward` использует два признака.
У embedding намеренно другой масштаб, чтобы было видно различие K и V:

```text
e=[2,2], a1=[1,-1], f1=[-1,1], Q=[0,-ln(2)]
V = [[2,2], [1,-1], [-1,1]]
K ≈ [[1,1], [1,-1], [-1,1]]
scores ≈ [-0.693, 0.693, -0.693]
weights ≈ [1/6, 4/6, 1/6]
weighted_values ≈ [[1/3,1/3], [2/3,-2/3], [-1/6,1/6]]
out ≈ [5/6, -1/6]
Обычная residual-сумма = [2,2]
```

RMS embedding равен 2, остальных источников — 1. Для ручного счёта scale
RMSNorm равен 1, маленьким epsilon пренебрегаем. Коэффициенты вычисляем по K,
но умножаем на исходные V. Поэтому первый взвешенный source — `[1/3,1/3]`,
а не `[1/6,1/6]`. В коде отдельно разобраны `stack`, `.float()`, RMSNorm,
`@`, softmax, `unsqueeze`, broadcasting, `.sum(dim=0)` и возврат типа.

## Файлы и запуск

Нужны Python 3.10+ и PyTorch с `nn.RMSNorm` (проверено локально на
PyTorch 2.11). Внешних Python-зависимостей, кроме PyTorch, нет.
Все команды ниже выполняются из корня репозитория; пути к данным
по умолчанию вычисляются от расположения скрипта, а не текущей директории.
В репозитории уже есть Shakespeare `input.txt`, 90% идут в train, 10% в val.

| Файл | Назначение |
|---|---|
| [`model.py`](model.py) | Полная tinyGPT и подробно прокомментированный Full AttnRes |
| [`train.py`](train.py) | Обучение, фиксированные eval batches, метрики, checkpoint, sample |
| [`generate.py`](generate.py) | Загрузка checkpoint и генерация |
| [`compare_runs.py`](compare_runs.py) | Проверка одинаковых настроек двух запусков, таблица JSON и loss plots |

Короткий запуск маленькой модели, соответствующей масштабу исходного MHA-примера:

```bash
python3 advanced_optimizations/attention_residuals/train.py \
  --device cpu --n-embd 32 --n-heads 4 --n-layers 3 \
  --block-size 8 --batch-size 32 --iters 100 --eval-interval 50 --eval-iters 5 \
  --sample-tokens 100 --out-dir /tmp/tinygpt-attnres-smoke
```

Обучение на **одной** GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python3 advanced_optimizations/attention_residuals/train.py \
  --device cuda --dtype bf16 --iters 3000 \
  --out-dir advanced_optimizations/attention_residuals/runs/shakespeare-bf16
```

CUDA-обучение проверяет, что видна ровно одна карта. Можно указать UUID
вместо индекса. Веса модели и AdamW остаются FP32; BF16 autocast применяется
к GEMM/self-attention и matmul scores внутри AttnRes.
Loss и градиенты проверяются на finite; применяется gradient clipping.

`autocast` — механизм PyTorch, который выбирает dtype для отдельных операций.
В BF16-режиме, например, matmul может выполняться в BF16 даже с FP32 inputs.
Внутри AttnRes `.float()` явно переводит inputs в FP32, но локального
отключения autocast больше нет: scores могут вычисляться в BF16.
На B200 с PyTorch `2.14.0+cu130` keys, softmax-веса и итоговый out
при этом остались FP32. Проверка двух запусков по 3000 шагов с seed 1337
дала validation loss 1.4983 с FP32-защитой и 1.5029 без неё; оба обучения
прошли устойчиво. Защиту убрали для простоты учебной реализации.
При обычном FP32-запуске внешнего autocast нет.
После расчёта `out.to(values.dtype)` возвращает тип входных values;
если они уже FP32, строка ничего не меняет. [Документация PyTorch](https://docs.pytorch.org/docs/2.11/amp.html#torch.autocast).

Обычный causal self-attention теперь всегда записан явно: QK, scale, mask,
softmax, weighted sum. Ветки SDPA и переключателя backend нет. Все heads
вычисляются вместе: три Linear `C→C` эквивалентны конкатенации отдельных
head-проекций из исходного примера. Матрица attention `T×T` материализуется.

Генерация из сохранённого checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 python3 advanced_optimizations/attention_residuals/generate.py \
  advanced_optimizations/attention_residuals/runs/shakespeare-bf16/checkpoint.pt \
  --device cuda --dtype bf16 --prompt $'ROMEO:\n' --tokens 1000 --temperature 0.8
```

Без CUDA можно загрузить тот же checkpoint с `--device cpu --dtype fp32`.
При загрузке старого checkpoint его поле `attention_backend` пропускается:
те же веса теперь выполняются через явную формулу self-attention.
Он содержит config, alphabet, state_dict, номер шага и последние eval metrics.
Это checkpoint для генерации; resume optimizer/RNG state не реализован.
Генерация пересчитывает обрезанный контекст, без KV cache.

В каталоге запуска сохраняются `config.json`, `metrics.jsonl`, `checkpoint.pt`
и `sample.txt`. На каждой оценке checkpoint обновляется. Повторное обучение
требует нового `--out-dir`, чтобы не перезаписать существующий запуск.
Eval использует отдельный generator и одинаковые batches на всех шагах;
dropout при оценке выключен. Поля `training_seconds` и `tokens_per_second`
учитывают только обучение, а `elapsed_seconds` — также eval и предыдущие
сохранения. GPU peak memory включает eval и обучение до текущего шага.

## Цена наивного Full AttnRes

Для `N` Transformer-блоков храним `2N+1` отдельных выходов `(B,T,C)`.
Если считать по `M=2N` вычислительным ветвям, история занимает `O(MBTC)`,
а число посещений источников всеми selectors —
`1+2+…+(M+1)=(M+1)(M+2)/2`, то есть работа `O(M²BTC)`.
Здесь нет дополнительного `T²` внутри AttnRes, но обычный self-attention
сохраняет собственную зависимость от длины контекста.

При `N=6, B=64, T=256, C=384` один FP32 source занимает 24 MiB,
вся финальная история из 13 sources — 312 MiB. **Это не пик обучения**:
`torch.stack`, normalized keys, weighted products, backward-saved tensors,
обычные attention/FFN activations, параметры и AdamW требуют больше памяти.
В этой версии stack и нормирование повторяются для каждого получателя.
Она предназначена для маленькой модели и понятного autograd, без fusion,
checkpointing, TP, pipeline communication или production-оптимизаций.

Снижение loss на Shakespeare проверяет работоспособность реализации.
Сравнение с обычными residuals при тех же настройках приведено ниже.

## Проверенное обучение на B200, 18 декабря 2026

**Исторические замеры ниже сделаны версией с SDPA.** В текущей учебной версии
self-attention записан явно; её время и память повторно не измерялись.
Исходные метрики и настройки сохранены без изменений.

На `gccore-b200` использовалась **одна GPU 4**, UUID
`GPU-6f08dc03-7abe-effe-7494-bfae1a1a3b21`, NVIDIA B200
(183359 MiB по `nvidia-smi`).
Модель: 10 798 913 параметров, 6 блоков, hidden 384, 6 heads,
контекст 256, batch 64, dropout 0.2. AdamW: LR `3e-4`, weight decay `0.01`,
gradient clipping `1.0`, seed 1337. PyTorch `2.14.0+cu130`, BF16 autocast,
FP32 AttnRes, SDPA, без `torch.compile`. Данные — включённый `input.txt`;
SHA-256 записан в `config.json`. Оценки: 30 batches на split, фиксированная
выборка, dropout выключен.

| Шаг | Train loss | Validation loss |
|---|---:|---:|
| 0 | 4.2837 | 4.2820 |
| 250 | 2.1742 | 2.2235 |
| 1000 | 1.4165 | 1.6195 |
| 2000 | 1.2468 | 1.5208 |
| 2250 | 1.2155 | **1.5007** |
| 3000 | **1.1504** | 1.5078 |

3000 training steps заняли **74.71 с**; цикл с eval и промежуточными
сохранениями до финального checkpoint — **81.51 с**. Эти времена не включают
инициализацию процесса и финальную генерацию. На последнем интервале —
**660 713 символов/с**. Пик `max_memory_allocated` — **6479.63 MiB (6.33 GiB)**,
`max_memory_reserved` — **7080 MiB (6.91 GiB)**. Это замеры одного запуска,
без отдельного performance A/B. Сохранён последний checkpoint, шаг 3000;
минимальный validation loss в этом запуске был на шаге 2250.

Проверены загрузка обученного checkpoint на CPU и B200,
FP32/BF16 генерация и finite logits.
Все 12 selectors с несколькими источниками получили ненулевые queries;
первый selector с единственным embedding ожидаемо сохранил нулевой query.

После загрузки на CPU в FP32, для prompt
`ROMEO:\nBut soft, what light through yonder window breaks?` финальный selector
действительно использует различные веса для разных токенов:

| Источник | Первая позиция `R` | Последняя позиция `?` |
|---|---:|---:|
| Embedding | 1.39% | 2.70% |
| FFN 1 | 16.01% | 3.61% |
| FFN 6 | 18.65% | 40.32% |

Показаны 3 из 13 источников; полные распределения — в `verification.json`.
Это подтверждает, что selectors ушли от равномерного среднего.

Начало отдельной генерации после загрузки checkpoint (`temperature=0.8`):

```text
ROMEO:
Why, here's Capulet, relish gentlemen
That every we will but so tender for Rome
```

Локальные артефакты этого запуска находятся в `runs/shakespeare-b200/`
(каталог исключён из Git): checkpoint, config, полная кривая `metrics.jsonl`,
`train.log`, `sample.txt` на 1000 новых символов и `verification.json`
с проверкой весов и SHA-256 исходников. Копия на сервере:
`/home/ivafanasev/tinygpt-attnres-20261218/advanced_optimizations/attention_residuals/runs/shakespeare-b200/`.

## Сравнение с обычными residuals на той же B200

В `ModelConfig` есть `residual_mode="full"` (по умолчанию) и `"standard"`.
Во втором режиме используется `StandardBlock` с обычными
`x = x + attention(LN(x))` и `x = x + FFN(LN(x))`. AttnRes-модулей,
истории глубины и финального selector в baseline нет. Embeddings, attention,
FFN, LayerNorm, LM head и обучение используют тот же код.
Старые checkpoints без поля `residual_mode` загружаются как Full AttnRes.

Baseline обучен отдельно 18 декабря 2026 на **той же GPU 4** и том же
PyTorch `2.14.0+cu130`. Параметры из раздела выше, seed 1337, текст и split,
3000 шагов, batch 64, BF16 autocast, SDPA, eval batches и clipping совпадают.
Оба запуска использовали `OMP_NUM_THREADS=4`, без `torch.compile`.
Это сравнение при одинаковом числе шагов и обработанных train-токенов,
а не при одинаковом времени обучения.

Проверено точное совпадение начальных значений **всех общих параметров**
и CPU RNG после создания моделей. Нулевые queries и единичные RMSNorm scales
не потребляют случайных чисел при инициализации. Отдельный generator для
train batches с тем же seed обеспечивает одинаковую последовательность
входных последовательностей, eval использует свою фиксированную выборку.
При добавлении baseline также проверили, что исходная версия Full AttnRes
из первого запуска и версия того сравнения давали идентичные начальные logits на CPU.

| Метрика | Обычные residuals | Full AttnRes |
|---|---:|---:|
| Параметры | 10 788 929 | 10 798 913 |
| Train loss, шаг 3000 | 1.2001 | **1.1504** |
| Validation loss, шаг 3000 | **1.4999** | 1.5078 |
| Лучший validation loss | **1.4999** (3000) | 1.5007 (2250) |
| Время только обучения | **28.67 с** | 74.71 с |
| Цикл train/eval до финального checkpoint | **32.03 с** | 81.51 с |
| Пик allocated | **1635.83 MiB (1.60 GiB)** | 6479.63 MiB (6.33 GiB) |
| Пик reserved | **1872 MiB (1.83 GiB)** | 7080 MiB (6.91 GiB) |

![Train и validation loss двух моделей](results/b200-seed1337/loss.png)

В этом запуске Full AttnRes быстрее снижает loss **по числу шагов**: например,
на шаге 1000 validation loss равен 1.6195 против 1.7185 у baseline.
После шага 2250 его train loss продолжает падать, а val немного растёт —
это согласуется с началом переобучения. К шагу 3000 baseline получает
меньший validation loss на **0.00787**; лучшие значения двух моделей близки.
Утверждать преимущество по качеству на основании одного seed нельзя.

Наивный Full AttnRes требует **2.61× времени обучения** и **3.96× peak allocated
memory** относительно baseline. Это цена данной явной реализации с повторными
`stack`, FP32 keys/scores/sum и сохранением промежуточных tensors для backward;
это не замер оптимизированного AttnRes или Block AttnRes. Разница числа
параметров — всего 9984; основное увеличение памяти связано с активациями.
Время измерено в отдельных последовательных запусках на одной карте;
повторных замеров для оценки разброса не проводилось.

Для просмотра в GitHub сохранены небольшие артефакты в
[`results/b200-seed1337/`](results/b200-seed1337/):

- [Сводные числа и совпадающие настройки](results/b200-seed1337/comparison.json).
- [Полная кривая Full AttnRes](results/b200-seed1337/full_metrics.jsonl) и
  [обычных residuals](results/b200-seed1337/standard_metrics.jsonl).
- [Проверка одинаковой инициализации](results/b200-seed1337/initialization-verification.json)
  и [SHA-256 исходников запусков](results/b200-seed1337/source_sha256.json).
- Config и samples обеих моделей, PNG и SVG графика.

Checkpoints остаются в исключённом из Git `runs/`. Локальная копия baseline:
`runs/standard-b200/checkpoint.pt`; на сервере:
`/home/ivafanasev/tinygpt-residual-comparison-20261218/advanced_optimizations/attention_residuals/runs/standard-b200/`.
Загрузка baseline checkpoint и генерация BF16 на B200 проверены отдельно.

### Запустить новое сравнение с явным attention

Два отдельных запуска, последовательно на одной GPU. Сейчас оба используют
явный self-attention; это не точное повторение старого SDPA-бенчмарка:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python3 advanced_optimizations/attention_residuals/train.py \
  --residual-mode full --dtype bf16 --seed 1337 --iters 3000 \
  --out-dir advanced_optimizations/attention_residuals/runs/repro-full
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python3 advanced_optimizations/attention_residuals/train.py \
  --residual-mode standard --dtype bf16 --seed 1337 --iters 3000 \
  --out-dir advanced_optimizations/attention_residuals/runs/repro-standard
python3 advanced_optimizations/attention_residuals/compare_runs.py \
  --full-run advanced_optimizations/attention_residuals/runs/repro-full \
  --standard-run advanced_optimizations/attention_residuals/runs/repro-standard \
  --out-dir /tmp/tinygpt-residual-comparison --plot
```

`compare_runs.py` проверяет совпадение гиперпараметров, data hash, eval steps,
PyTorch, GPU UUID и варианта self-attention, копирует небольшие артефакты
и вычисляет сравнение. Старый SDPA-запуск с новым manual-запуском он не сравнивает.
Для необязательного `--plot` дополнительно нужен `matplotlib`;
для обучения и сравнения чисел достаточно PyTorch и стандартной библиотеки.
