---
date: 11-12-2026
topic: "Прогноз веб-трафика на гетерофильном графе WikipediaNetwork (squirrel): регрессия с log10 против дискретизации KBinsDiscretizer, честное сравнение подходов и подбор гиперпараметров GNN"
tags:
  - машинное_обучение
  - node_regression
  - squirrel
  - kbins_discretizer
  - log10
  - гетерофилия
  - гиперпараметры
  - pytorch_geometric
  - дополнительные_темы
  - obsidian
---

# Прогноз трафика на графе `squirrel`: `KBinsDiscretizer` vs `log10` и подбор гиперпараметров

> [!warning] Границы источников (внешний практический материал)
> Тема **ДЗ 6** (`squirrel`, `KBinsDiscretizer`, `log10`-трансформация таргета, node regression на гетерофильном графе и систематический подбор гиперпараметров) **отсутствует** и в конспектах лекций, и в `GNcourseBook/GNcourseBook.pdf`. Данный конспект составлен на основе стандартного стека `PyTorch Geometric` и `scikit-learn` в том же инженерном формате, чтобы полностью закрыть недостающую теорию и практику.

### 💡 Ключевой понятийный аппарат (Glossary)

* **[[WikipediaNetwork]] (`squirrel`):** Граф страниц английской Википедии по теме «белки» (`5201` вершина, `~217 тыс.` направленных рёбер, `2089` бинарных признаков ключевых слов). Целевая переменная — средний месячный веб-трафик страницы.
* **[[Node Regression]]:** Задача предсказания **непрерывного** числа для каждой вершины графа (выход сети `[N, 1]`, функция потерь `MSELoss` / `HuberLoss` / `L1Loss`).
* **[[Гетерофилия]] (Heterophily):** Свойство графа, при котором соединённые ребром вершины часто имеют **разные** значения целевой переменной (в отличие от гомофильной `Cora`). На гетерофильных графах обычное усреднение `GCNConv` может размывать сигнал, и важно сохранять собственные признаки узла (`SAGEConv`, residual/skip-connections).
* **[[Скошенное распределение]] (Heavy-tailed / Right-skewed):** Распределение, где большинство значений малы (десятки–сотни просмотров), но есть единичные «суперзвёзды» с сотнями тысяч просмотров.
* **[[Логарифмирование таргета]] (`log10`):** Монотонное сжатие масштаба $\tilde{y} = \log_{10}(y + 1)$, переводящее мультипликативные ошибки («ошиблись в 2 раза») в аддитивные и стабилизирующее градиенты `MSELoss`.
* **[[KBinsDiscretizer]]:** Трансформер из `sklearn.preprocessing` (в условии задания назван *KBins transformer*), разбивающий непрерывную целевую переменную на $K$ интервалов (бинов), превращая регрессию в классификацию на $K$ классов.
* **[[Стратегии биннинга]]:** `quantile` (одинаковое число объектов в каждом бине — сбалансированные классы), `uniform` (равная ширина интервалов), `kmeans` (границы по 1D k-means).
* **[[RMSE]] / [[MAE]] / [[R²]]:** Метрики качества регрессии; для скошенного трафика важно считать их **в лог-шкале** (или RMSLE), а также при необходимости в исходной шкале.

---

## 1. Датасет `squirrel`: критичная ловушка `geom_gcn_preprocess`

У `WikipediaNetwork` в `PyTorch Geometric` есть булев флаг `geom_gcn_preprocess`, значение которого **по умолчанию равно `True`** — и именно на этом спотыкается большинство студентов:

| Параметр | `geom_gcn_preprocess=True` (по умолчанию!) | `geom_gcn_preprocess=False` (**нужно для ДЗ 6!**) |
|---|---|---|
| Что лежит в `data.y` | **Уже дискретизированные 5 классов `{0, 1, 2, 3, 4}`** (`int64`) | **Сырой непрерывный трафик** (`float32`, от единиц до >500 000) |
| Маски `train/val/test` | Готовые матрицы `[5201, 10]` (10 сплитов) | **Отсутствуют** — нужно создать свои маски вручную |
| Можно ли применить `log10` и `KBinsDiscretizer`? | **Нет!** Таргет уже разбит на квантили авторами Geom-GCN | **Да!** Именно здесь есть исходный непрерывный трафик |

```python
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.datasets import WikipediaNetwork
from torch_geometric.utils import to_undirected

# ВАЖНО: geom_gcn_preprocess=False даёт непрерывный трафик в data.y!
dataset = WikipediaNetwork(root=".", name="squirrel", geom_gcn_preprocess=False)
data = dataset[0]

# Переводим рёбра в неориентированные (или протестируйте оба варианта: направленный vs неориентированный!)
data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)

y_raw = data.y.numpy()  # shape: (5201,), float32
print("Nodes:", data.num_nodes, "Features:", data.num_node_features)
print("Traffic min/median/p95/max:",
      np.min(y_raw), np.median(y_raw), np.percentile(y_raw, 95), np.max(y_raw))

# Разделение на train (60%) / val (20%) / test (20%)
# Для устойчивости стратифицируем по временным квантилям трафика!
strat_bins = np.digitize(y_raw, np.quantile(y_raw, [0.2, 0.4, 0.6, 0.8]))
idx = np.arange(data.num_nodes)
train_idx, tmp_idx = train_test_split(idx, test_size=0.4, stratify=strat_bins, random_state=42)
val_idx, test_idx = train_test_split(tmp_idx, test_size=0.5, stratify=strat_bins[tmp_idx], random_state=42)

data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
data.val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
data.test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
data.train_mask[train_idx] = True
data.val_mask[val_idx] = True
data.test_mask[test_idx] = True
```

> [!warning] Почему на `squirrel` не стоит ограничиваться только обычным `GCNConv`
> Граф ссылок Википедии **гетерофильный**: малопопулярная статья (трафик ~20) часто ссылается на мегапопулярную обзорную статью (трафик ~200 000). Обычный `GCNConv` смешивает собственные признаки узла и соседей в одной сумме. Архитектуры, которые **разделяют** собственный вектор $h_v$ и агрегат соседей ([[GraphSAGE]] `SAGEConv`, либо `GCN`/`GATv2` с **residual / skip-связями** из [[2026.10.19]] раздел 6.4), обычно заметно лучше справляются с гетерофильными графами.

---

## 2. Зачем трансформировать трафик: `log10` против `KBinsDiscretizer`

Если учить нейросеть с `MSELoss` прямо на сыром трафике `y_raw`:
* Ошибка на одной популярной странице (`100 000` vs `80 000`) даёт вклад в квадрат ошибки $4 \cdot 10^8$.
* Ошибка в 10 раз на обычной странице (`100` vs `10`) даёт всего $8.1 \cdot 10^3$ — в **50 000 раз меньше**!
* В результате градиенты полностью определяются горсткой выбросов, а для 95% страниц сеть предсказывает почти константу.

Два классических способа решить эту проблему:

```mermaid
flowchart TD
    Y["Сырой трафик y_raw (тяжёлый хвост)"] --> L["Подход A: log10(y + 1)"]
    Y --> K["Подход B: KBinsDiscretizer(n_bins=K, strategy=...)"]
    L --> Reg["GNN-регрессор: выход [N, 1] + MSELoss / HuberLoss"]
    K --> Cls["GNN-классификатор: выход [N, K] + CrossEntropyLoss"]
    Reg --> Cmp1["Единая шкала сравнения 1: бины (Accuracy / Macro-F1 / QWK)"]
    Cls --> Cmp1
    Reg --> Cmp2["Единая шкала сравнения 2: числа в log10 (RMSE / MAE / R²)"]
    Cls --> Cmp2
```

### 2.1. Подход A: `log10`-трансформация (Node Regression)

Сжимаем таргет логарифмом по основанию 10 (прибавляем `+1`, чтобы безопасно обработать возможные нули `y == 0`):

$$\tilde{y} = \log_{10}(y + 1), \qquad \hat{y} = 10^{\hat{\tilde{y}}} - 1.$$

**Физический смысл:** ошибка $\pm 0.3$ в шкале $\log_{10}$ означает ошибку ровно в $10^{0.3} \approx 2$ раза — одинаково честно как для страницы с трафиком `50`, так и для страницы с трафиком `50 000`!

```python
y_log = torch.log10(data.y.clamp(min=0) + 1.0)  # shape: [N], значения примерно в [0, 6]

# В цикле обучения (node regression):
# out = model(data.x, data.edge_index).squeeze(-1)   # [N, 1] -> [N]
# loss = F.mse_loss(out[data.train_mask], y_log[data.train_mask])
# (или F.smooth_l1_loss / HuberLoss для устойчивости к оставшимся выбросам)
```

> [!warning] Не забывайте `.squeeze(-1)` в `MSELoss`!
> Если выход регрессора имеет shape `[N, 1]`, а целевой вектор `y_log` — shape `[N]`, то `F.mse_loss(out, y_log)` в PyTorch выполнит **broadcasting в матрицу `[N, N]`** и посчитает бессмысленную ошибку между всеми парами узлов (и может уронить память)! Всегда приводите оба тензора к одинаковому shape `[N]` через `.squeeze(-1)`.

### 2.2. Подход B: `KBinsDiscretizer` (Node Classification)

Преобразуем непрерывный трафик в $K$ упорядоченных категорий (`0 .. K-1`):

```python
from sklearn.preprocessing import KBinsDiscretizer

# ВАЖНО: fit ТОЛЬКО на train_mask, чтобы границы бинов не подглядывали в val/test!
kbins = KBinsDiscretizer(
    n_bins=5,                # гиперпараметр: 3, 5, 10...
    encode="ordinal",        # возвращает номера классов 0..n_bins-1 (а не one-hot)
    strategy="quantile",     # "quantile" (равные классы) | "uniform" | "kmeans"
)

y_train_2d = y_raw[train_idx].reshape(-1, 1)
kbins.fit(y_train_2d)

y_bins = kbins.transform(y_raw.reshape(-1, 1)).astype(np.int64).ravel()  # shape: (5201,)
y_bins_t = torch.tensor(y_bins, dtype=torch.long)

print("Границы бинов (bin_edges_):", kbins.bin_edges_[0])
print("Размеры классов на train:", np.bincount(y_bins[train_idx]))
```

**Выбор `strategy` на скошенном трафике — критический момент:**
* **`strategy="uniform"`** делит отрезок `[min, max]` на равные по ширине куски: из-за выброса `500 000` в бин `0` (`[0, 100 000]`) попадёт **~98% всех страниц**, а остальные 4 бина окажутся почти пустыми! (Но `uniform` отлично работает, если применить `KBinsDiscretizer` уже поверх `log10(y + 1)` — это тоже отличный вариант для сравнения!)
* **`strategy="quantile"`** делит так, чтобы в каждом классе на train было примерно по $100\% / K$ вершин (идеальный баланс классов).
* **`strategy="kmeans"`** находит кластеры трафика в 1D, но тоже чувствителен к крайним выбросам.

---

## 3. Как ЧЕСТНО сравнить `KBinsDiscretizer` и `log10`

Напрямую сравнивать `CrossEntropyLoss` одного метода и `MSELoss` другого **нельзя** — это разные шкалы и разные типы выходов. Чтобы сравнение было корректным, переведите прогнозы **обеих моделей в общие метрики** (лучше сразу по обеим осям):

### Ось 1: сравнение как классификации в одних и тех же бинах `kbins`

Регрессионный прогноз `pred_log` переводим обратно в сырой трафик $\hat{y} = \max(0, 10^{\text{pred\_log}} - 1)$, затем прогоняем через **тот же самый** обученный на train `kbins.transform(...)` и сравниваем с `KBins`-классификатором по:
* `accuracy_score`
* `f1_score(..., average="macro")`
* `cohen_kappa_score(..., weights="quadratic")` (QWK — учитывает **порядковость** бинов: ошибка «бин 0 вместо бина 1» штрафуется слабее, чем «бин 0 вместо бина 4»!).

### Ось 2: сравнение как регрессии в лог-шкале `log10(y + 1)`

Классификатор на `KBins` выдаёт вероятности классов $p = \operatorname{softmax}(\text{logits}) \in \mathbb{R}^{N \times K}$. Чтобы получить из них непрерывный прогноз в шкале `log10`:
1. Посчитайте на `train_mask` **репрезентативное значение каждого бина** $c_k$ в лог-шкале (например, среднее или медиану `y_log[train_mask & (y_bins == k)]`, либо `np.log10(kbins.inverse_transform(...) + 1)`).
2. Возьмите математическое ожидание прогноза:
   $$\hat{\tilde{y}}_{\text{kbins}} = \sum_{k=0}^{K-1} p_k \cdot c_k \quad \text{(мягкая регрессия через softmax)}$$
   или жёстко $c_{\arg\max_k p_k}$ — и сравните по `RMSE`, `MAE` и `R²` с прямой `log10`-регрессией!

```python
import numpy as np
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, f1_score,
    mean_absolute_error, r2_score, root_mean_squared_error,
)

def compare_on_mask(mask_np, y_raw, y_log_np, kbins, pred_log_reg, probs_cls):
    # Истинные значения и бины
    y_true_log = y_log_np[mask_np]
    y_true_bin = kbins.transform(y_raw[mask_np].reshape(-1, 1)).astype(int).ravel()

    # 1) Регрессор (log10) -> бины
    pred_raw_reg = np.clip(10.0 ** pred_log_reg[mask_np] - 1.0, 0.0, None)
    pred_bin_reg = kbins.transform(pred_raw_reg.reshape(-1, 1)).astype(int).ravel()

    # 2) Классификатор (KBins) -> бины и непрерывный прогноз в log10-шкале
    pred_bin_cls = probs_cls[mask_np].argmax(axis=1)
    # Центры бинов считаем строго по train_mask (передавать извне в реальном коде!)
    train_bin_means_log = np.array([
        y_log_np[train_idx][y_bins[train_idx] == k].mean()
        for k in range(kbins.n_bins)
    ])
    pred_log_cls = probs_cls[mask_np] @ train_bin_means_log  # shape: (N_mask,)

    for name, p_bin, p_log in [
        ("log10 regression", pred_bin_reg, pred_log_reg[mask_np]),
        ("KBins classifier", pred_bin_cls, pred_log_cls),
    ]:
        print(
            f"{name:18s} | "
            f"Acc={accuracy_score(y_true_bin, p_bin):.4f} "
            f"MacroF1={f1_score(y_true_bin, p_bin, average='macro'):.4f} "
            f"QWK={cohen_kappa_score(y_true_bin, p_bin, weights='quadratic'):.4f} | "
            f"Log-RMSE={root_mean_squared_error(y_true_log, p_log):.4f} "
            f"Log-MAE={mean_absolute_error(y_true_log, p_log):.4f} "
            f"Log-R2={r2_score(y_true_log, p_log):.4f}"
        )
```

---

## 4. Гибкая GNN-архитектура и систематический подбор гиперпараметров

Чтобы легко сравнивать разные слои (`GCNConv`, `SAGEConv`, `GATv2Conv`), число слоёв, `hidden_dim`, `dropout` и residual-связи для обоих режимов (`out_dim=1` для `log10` и `out_dim=n_bins` для `KBins`), удобно оформить параметризуемый класс модели:

```python
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv

class FlexibleNodeGNN(nn.Module):
    def __init__(
        self,
        in_dim,
        hidden_dim,
        out_dim,
        conv_type="sage",
        num_layers=2,
        dropout=0.3,
        use_residual=True,
    ):
        super().__init__()
        self.dropout = dropout
        self.use_residual = use_residual
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            if conv_type == "gcn":
                self.convs.append(GCNConv(hidden_dim, hidden_dim))
            elif conv_type == "sage":
                self.convs.append(SAGEConv(hidden_dim, hidden_dim))
            elif conv_type == "gat":
                self.convs.append(GATv2Conv(hidden_dim, hidden_dim // 4, heads=4, concat=True))
            else:
                raise ValueError(f"Unknown conv_type: {conv_type}")
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, edge_index):
        h = F.relu(self.input_proj(x))                       # [N, hidden_dim]
        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, edge_index)
            h_new = norm(h_new)
            h_new = F.relu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)
            h = h + h_new if self.use_residual else h_new    # skip-connection против over-smoothing
        return self.head(h)                                  # [N, out_dim]
```

### План подбора гиперпараметров (без утечки теста!)

| Гиперпараметр | Рекомендуемая сетка | Зачем варьировать на `squirrel` |
|---|---|---|
| `conv_type` | `["gcn", "sage", "gat"]` (+ бейзлайн `MLP`) | Проверка эффекта гетерофилии: помогает ли граф вообще и какая агрегация лучше |
| `hidden_dim` | `[32, 64, 128, 256]` | В `squirrel` `2089` входных признаков — слишком малый hidden создаст бутылочное горлышко |
| `num_layers` | `[1, 2, 3]` | На гетерофильных графах 3+ слоя часто переглаживают сигнал; `1–2` с residual обычно сильнее |
| `dropout` | `[0.2, 0.4, 0.5]` | Сильная регуляризация против переобучения на 2089 разреженных признаках |
| `lr` / `weight_decay` | `lr in [1e-3, 3e-3, 1e-2]`, `wd in [1e-4, 5e-4, 1e-3]` | Стабильность сходимости Adam |
| `n_bins` / `strategy` | `n_bins in [3, 5, 10]`, `strategy in ["quantile", "uniform", "kmeans"]` | Как дискретизация влияет на точность классификации и восстановленную Log-RMSE |

**Паттерн цикла подбора (Grid / Random Search по `val_mask` + Early Stopping):**

```python
from itertools import product

param_grid = {
    "conv_type": ["gcn", "sage", "gat"],
    "hidden_dim": [64, 128],
    "num_layers": [2, 3],
    "dropout": [0.3, 0.5],
    "lr": [1e-3, 5e-3],
    "weight_decay": [5e-4],
}

results = []
keys = list(param_grid.keys())
for values in product(*param_grid.values()):
    cfg = dict(zip(keys, values))
    # train_and_eval_on_val фиксирует seed, применяет early stopping по val_loss / val_metric
    # и возвращает лучшую валидационную метрику + сохранённый best_state (НЕ трогая test_mask!)
    val_metric, best_state = train_and_eval_on_val(data, cfg)
    results.append((val_metric, cfg, best_state))

# Сортируем по валидационной метрике (для RMSE — по возрастанию, для Macro-F1 — по убыванию)
best_val, best_cfg, best_state = min(results, key=lambda x: x[0])
print("Best config by validation:", best_cfg, "Val metric:", best_val)
# И только ОДИН раз оцениваем лучшую модель на data.test_mask!
```

---

## 🎯 Студенческий чек-лист: Требования и типичные ошибки

> [!tip] На что обратить внимание при выполнении ДЗ 6
> 1. **[Критичный флаг `geom_gcn_preprocess=False`]:** Без него в `data.y` окажутся уже готовые 5 классов, а не исходный трафик — и сравнение `KBinsDiscretizer` с `log10` потеряет смысл.
> 2. **[Утечка в `KBinsDiscretizer`]:** Вызывайте `.fit(...)` строго на `y_raw[train_mask]`, а на `val`/`test` — только `.transform(...)`. То же касается расчёта средних значений бинов для обратного перевода в лог-шкалу.
> 3. **[Broadcasting в `MSELoss`]:** Всегда делайте `.squeeze(-1)` для выхода `[N, 1]` перед `F.mse_loss(..., y_log)`, иначе PyTorch молча посчитает матрицу `[N, N]`.
> 4. **[Стратегия `uniform` на сыром трафике]:** Если используете `KBinsDiscretizer(strategy="uniform")`, проверьте распределение классов через `np.bincount` — на сыром трафике почти всё упадёт в один бин; сравните с `strategy="quantile"` и `strategy="kmeans"`.
> 5. **[Сопоставимость метрик]:** Не сравнивайте напрямую `CrossEntropy` с `MSE` — переведите прогнозы обеих моделей в общие метрики (бины: `Macro-F1`/`QWK`, и лог-шкала: `Log-RMSE`/`Log-MAE`/`Log-R²`).
> 6. **[Честный подбор гиперпараметров]:** Перебор конфигурации, выбор числа эпох (early stopping) и выбор лучшей архитектуры делаются строго по `val_mask`, а финальная таблица сравнения строится на отложенной `test_mask`.
> 7. **[Бейзлайн и гетерофилия]:** Обязательно включите в сравнение `SAGEConv` / residual-связи (а в идеале и простой `MLP` без рёбер) — на гетерофильном `squirrel` это помогает понять, даёт ли структура графа реальный прирост.
