---
date: 11-12-2026
topic: "Обучение неотрицательных упорядоченных эмбеддингов подграфов (Order Embedding) на базе Graph Isomorphism Network (GIN): геометрия, исправление багов ноутбука, генерация корпуса графов и оценка качества"
tags:
  - машинное_обучение
  - gin
  - order_embeddings
  - подграфы
  - pytorch_geometric
  - дополнительные_темы
  - obsidian
---

# Неотрицательный упорядоченный эмбеддинг подграфов на основе GIN

> [!info] Источники и связь с курсом
> Конспект объединяет материалы [[2026.11.09]] (архитектура [[GIN]]), [[2026.11.23]] (теория и баги `OrderEmbedding`), исходный ноутбук `GNcourseBook/CodeExamples/09.SearchSubgraph.ipynb` (откуда добавлен пропущенный в [[2026.11.23]] генератор синтетического датасета графов) и транскрипцию от 23.11.2026, где преподаватель прямо сформулировал задачу заменить `GCNConv` на `GINConv`. Материал полностью закрывает **ДЗ 5**.

### 💡 Ключевой понятийный аппарат (Glossary)

* **[[Subgraph Isomorphism]]:** Задача проверить, входит ли граф-запрос $A$ (subgraph) в граф-кандидат $B$ (supergraph). В общем случае задача NP-полная; нейросетевой эмбеддинг даёт быструю приближённую проверку за $O(D)$.
* **[[Неотрицательный упорядоченный эмбеддинг]] (Order Embedding):** Отображение графа в вектор неотрицательного ортанта $z_G \in \mathbb{R}_{\ge 0}^D$, где отношение «$A$ является подграфом $B$» кодируется покомпонентным неравенством $z_{A,i} \le z_{B,i}$ для всех координат $i = 1 \dots D$.
* **[[Нарушение порядка]] ($E(A, B)$):** Неотрицательный штраф $E(A, B) = \|\operatorname{ReLU}(z_A - z_B)\|_2^2$, равный $0$ тогда и только тогда, когда $z_A \le z_B$ по всем координатам.
* **[[Graph Isomorphism Network]] (GIN):** Архитектура GNN с суммирующей агрегацией и MLP внутри каждого слоя, достигающая выразительности 1-WL теста на мультимножествах соседей.
* **[[Global Add Pooling]]:** Суммирование векторов всех вершин графа в один вектор графа (`global_add_pool`). В отличие от `mean`, естественно поддерживает рост координат при добавлении узлов в надграф.
* **[[Node-induced Subgraph]]:** Подграф на подмножестве вершин $S \subseteq V$, включающий все рёбра исходного графа между вершинами из $S$.
* **[[Contrastive Loss]]:** Функция потерь на парах графов, сводящая $E(A, B) \to 0$ для положительных пар ($A \subseteq B$) и раздвигающая отрицательные пары не меньше чем на порог $\gamma$.

---

## 1. Геометрия Order Embedding и почему здесь нужен именно GIN

### 1.1. Геометрический смысл неравенства $z_A \le z_B$

Каждый граф $G$ отображается в точку $z_G \in \mathbb{R}_{\ge 0}^D$ (первый квадрант/ортант). Если $z_B = (4, 5)$, то все точки внутри прямоугольника $[0, 4] \times [0, 5]$ интерпретируются как **подграфы** графа $B$:

```text
z2
 ^
 5 |--------* B = (4, 5)     <- прямоугольник [0,4] x [0,5] = все подграфы B
   |        |
 3 |   * A  |                <- A = (2, 3): z_A <= z_B => E(A, B) = 0 (подграф!)
   |        |
 1 |        |     * C (6, 1) <- C = (6, 1): z_C1 > z_B1 => E(C, B) = (6-4)^2 = 4 (не подграф)
 0 +--------+---------> z1
   0        4     6
```

**Ключевые свойства отношения порядка** автоматически выполняются в геометрии $\mathbb{R}_{\ge 0}^D$:
1. **Рефлексивность:** $z_A \le z_A$ ($A \subseteq A$).
2. **Транзитивность:** если $A \subseteq B$ и $B \subseteq C$, то $z_A \le z_B \le z_C \implies A \subseteq C$.
3. **Антисимметрия:** если $z_A \le z_B$ и $z_B \le z_A$, то $z_A = z_B$.

### 1.2. Почему замена `GCNConv` + `mean` на `GINConv` + `sum` принципиальна

В исходном ноутбуке `09.SearchSubgraph.ipynb` использовались 1 слой `GCNConv` и ручной **mean pooling**. Для задачи вхождения подграфов у этой связки сразу две системные слабости:

| Компонент | Исходник (`GCNConv` + `mean`) | Улучшение (`GINConv` + `global_add_pool`) |
|---|---|---|
| **Агрегация соседей** | Симметричное усреднение — не различает графы с одинаковыми пропорциями признаков (`{0, 1}` vs `{0, 0, 1, 1}`) | Сумма + `MLP`: $h_v^{(k)} = \operatorname{MLP}^{(k)}\!\left((1+\varepsilon)h_v^{(k-1)} + \sum_{u \in N(v)} h_u^{(k-1)}\right)$ — инъективна на мультимножествах (уровень 1-WL) |
| **Graph Readout** | `mean` делит на число вершин: при переходе от подграфа $A$ к надграфу $B$ среднее может **уменьшиться**, мешая условию $z_A \le z_B$ | `global_add_pool` суммирует по вершинам: если представления узлов неотрицательны (`ReLU`), добавление новых узлов и рёбер **естественно увеличивает** координаты $z_B$ относительно $z_A$! |
| **Выразительность** | 1 слой видит только 1-hop окрестность | 2–3 слоя `GINConv` с конкатенацией pooling разных глубин (`h1`, `h2`, `h3`) видят структуру на 2–3 шага |

> [!warning] Важная оговорка об «идеальности» GIN
> Как подчёркивалось в [[2026.11.23]], `GIN` существенно повышает структурную выразительность по сравнению с `GCN`, но всё равно остаётся **приближённым** (1-WL) методом и не превращает сеть в точный решатель NP-полной задачи subgraph isomorphism для всех возможных графов.

---

## 2. Архитектура `GINOrderEmbedding`: как гарантировать неотрицательность

В исходнике `09.SearchSubgraph.ipynb` последний слой `nn.Linear(hidden_dim, embed_dim)` не имел активации и спокойно выдавал отрицательные числа. Для **неотрицательного** упорядоченного эмбеддинга на выходе обязательно нужно ограничение $z_G \ge 0$.

### Выбор выходной функции неотрицательности

| Вариант на выходе | Формула | Плюсы и подводные камни |
|---|---|---|
| **`F.relu(z)`** *(базовый из [[2026.11.23]])* | $\max(0, z)$ | Просто, точно даёт `0`; риск «умирающих нейронов» (если вся координата ушла в `< 0`, градиент обнуляется) |
| **`F.softplus(z)`** *(часто стабильнее в обучении)* | $\log(1 + e^z) > 0$ | Гладкая, всюду ненулевой градиент, строго положительна, нет мёртвых координат |
| **`torch.abs(z)`** | $\|z\|$ | Сохраняет градиент почти всюду, но меняет знак у нуля |

### Реализация энкодера на базе `GINConv`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool

def make_gin_mlp(in_dim, out_dim):
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.BatchNorm1d(out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, out_dim),
        nn.ReLU(),
    )

class GINOrderEmbedding(nn.Module):
    """Неотрицательный упорядоченный эмбеддинг графов на основе GIN."""
    def __init__(self, node_dim, hidden_dim=32, embed_dim=16, num_layers=3, nonneg="softplus"):
        super().__init__()
        self.convs = nn.ModuleList()
        for layer in range(num_layers):
            in_d = node_dim if layer == 0 else hidden_dim
            # train_eps=True делает epsilon обучаемым параметром
            self.convs.append(GINConv(make_gin_mlp(in_d, hidden_dim), train_eps=True))

        # Конкатенируем graph-readout после каждого слоя (как в GIN из 2026.11.09)
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim * num_layers, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.nonneg = nonneg

    def forward(self, x, edge_index, batch):
        h = x
        pooled = []
        for conv in self.convs:
            h = conv(h, edge_index)                # [N_total, hidden_dim]
            pooled.append(global_add_pool(h, batch))  # [G, hidden_dim]

        graph_repr = torch.cat(pooled, dim=1)      # [G, hidden_dim * num_layers]
        z = self.projection(graph_repr)            # [G, embed_dim]

        if self.nonneg == "relu":
            return F.relu(z)                       # z >= 0
        return F.softplus(z)                       # z > 0 (без мёртвых нейронов)
```

**Контроль shapes для батча из `G=32` графов (`node_dim=4`, `hidden_dim=32`, `num_layers=3`, `embed_dim=16`):**

| Этап | Shape | Комментарий |
|---|---:|---|
| Вход `x`, `edge_index`, `batch` | `[N_total, 4]`, `[2, E_total]`, `[N_total]` | `Batch.from_data_list(...)` объединяет 32 графа |
| Каждый `GINConv` | `[N_total, 32]` | Сумма по соседям + обучаемый `(1 + eps)` + 2-слойный MLP |
| Каждый `global_add_pool` | `[32, 32]` | По одному вектору на граф на каждой глубине |
| `torch.cat(pooled, dim=1)` | `[32, 96]` | Многомасштабное представление графа |
| Выход `F.softplus(self.projection(...))` | `[32, 16]` | Неотрицательный упорядоченный эмбеддинг $z_G \in \mathbb{R}_{\ge 0}^{16}$ |

> [!warning] Подводный камень `BatchNorm1d` на одиночном графе в `train()`-режиме
> Если в батче окажется ровно 1 вершина (`N_total == 1`), `BatchNorm1d` в режиме `model.train()` бросит ошибку (`Expected more than 1 value per channel`). В режиме оценки всегда вызывайте `model.eval()` и `torch.no_grad()`, а при генерации подграфов следите, чтобы у подграфа было хотя бы 2–3 вершины.

---

## 3. Генерация данных, исправление багов пар и функция потерь

### 3.1. Генерация корпуса графов (пропущенный фрагмент из `09.SearchSubgraph.ipynb`)

В исходном ноутбуке графы генерировались синтетически (`num_nodes` от 3 до 8, `node_dim=4`, `edge_prob=0.4`), из-за чего при попытке выбрать 4 вершины для подграфа на графе из 3 вершин возникало исключение, которое молча проглатывалось голым `except: pass`.

**Чистый генератор синтетического датасета с разделением графов на `train` и `val/test`:**

```python
from itertools import combinations
import random
import torch
from torch_geometric.data import Data
from torch_geometric.utils import subgraph

def make_random_graphs(num_graphs=120, min_nodes=6, max_nodes=14, node_dim=4, edge_prob=0.35, seed=42):
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    graphs = []
    for _ in range(num_graphs):
        n = rng.randint(min_nodes, max_nodes)
        # Если важна чисто структурная задача — можно использовать torch.ones(n, 1) или степени;
        # здесь сохраняем 4D-признаки как в ноутбуке (или замените на TUDataset вроде MUTAG/PROTEINS!)
        x = torch.randn(n, node_dim, generator=gen)
        edges = []
        for u, v in combinations(range(n), 2):
            if rng.random() < edge_prob:
                edges.append([u, v])
                edges.append([v, u])
        edge_index = (
            torch.tensor(edges, dtype=torch.long).t().contiguous()
            if edges else torch.empty((2, 0), dtype=torch.long)
        )
        graphs.append(Data(x=x, edge_index=edge_index))
    return graphs

def extract_induced_subgraph(data, node_idx):
    node_idx = torch.tensor(node_idx, dtype=torch.long)
    edge_index, _ = subgraph(node_idx, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes)
    return Data(x=data.x[node_idx].clone(), edge_index=edge_index)
```

> [!tip] Не забывайте про реальный датасет!
> Помимо синтетических графов из `09.SearchSubgraph.ipynb`, тот же код `GINOrderEmbedding` отлично обучается на реальных графах из курса — например, `TUDataset(root=".", name="MUTAG")` или `PROTEINS` (см. [[2026.11.09]]). Главное — **разделить исходные графы на `train_graphs` и `test_graphs` ДО генерации пар**, чтобы тестировать модель на действительно незнакомых графах!

### 3.2. Исправление порядка пар `(sub, super)` и функций потерь

Напоминание про главный баг исходника `09.SearchSubgraph.ipynb` (разобранный в [[2026.11.23]]):
* В исходнике генерировался подграф `g2 ⊆ g1`, но в пару клали **`(g1, g2)`** (сначала надграф, потом подграф!).
* При этом `order_loss(sub_embed, super_embed)` вычисляет `ReLU(sub_embed - super_embed) ** 2`.
* **Правильный порядок:** в положительной паре первым всегда идёт **подграф (`sub`)**, вторым — **надграф (`super`)**: `(g2, g1)`.

**Функции потерь (исправленная версия с защитой от пустого класса в батче):**

```python
def order_violation(sub_embed, super_embed):
    """E(sub, super) = ||ReLU(z_sub - z_super)||_2^2, shape: [B]."""
    return torch.sum(F.relu(sub_embed - super_embed) ** 2, dim=1)

def order_contrastive_loss(sub_embed, super_embed, labels, margin=1.0):
    """
    Положительные пары (label == 1): sub ⊆ super => минимизируем E(sub, super) -> 0.
    Отрицательные пары (label == 0): sub ⊄ super => требуем E(sub, super) >= margin
                                     (либо евклидово расстояние >= margin).
    """
    pos_mask = labels == 1
    neg_mask = labels == 0

    loss = sub_embed.new_zeros(())
    if pos_mask.any():
        pos_e = order_violation(sub_embed[pos_mask], super_embed[pos_mask])
        loss = loss + pos_e.mean()
    if neg_mask.any():
        # Вариант 1 (строго по порядку, как в статье Order Embeddings, Vendrov et al. / NeuroMatch):
        neg_e = order_violation(sub_embed[neg_mask], super_embed[neg_mask])
        loss = loss + F.relu(margin - neg_e).mean()
        # Вариант 2 (как в ноутбуке преподавателя — по L2-норме):
        # dist = torch.norm(sub_embed[neg_mask] - super_embed[neg_mask], dim=1)
        # loss = loss + (F.relu(margin - dist) ** 2).mean()
    return loss
```

> [!important] Разница двух вариантов `neg_loss` — отличная тема для вывода в отчёте!
> * **Вариант с `F.relu(margin - neg_e)` (канонический Order Embedding / NeuroMatch):** штрафует отрицательную пару, только если $z_{\text{sub}}$ случайно «влез» внутрь параллелепипеда $z_{\text{super}}$ (то есть $E(\text{sub}, \text{super}) < \gamma$). Он **напрямую** обучает именно направленное правило вхождения (включая пары вида `(supergraph, subgraph)` как жёсткие негативы!).
> * **Вариант из ноутбука с `torch.norm(z_sub - z_super)`:** просто раздвигает векторы отрицательной пары в пространстве на расстояние $\gamma$. Если в негативах брать и случайные несвязанные графы, и перевёрнутые пары `(g_super, g_sub)`, вариант с `neg_e` даёт гораздо более чёткое разделение по порогу $E(A, B)$.

### 3.3. Генерация сбалансированных пар (включая «жёсткие» негативы)

```python
def generate_pairs(graphs, num_pos_pairs=400, seed=42):
    rng = random.Random(seed)
    pairs, labels = [], []

    for _ in range(num_pos_pairs):
        # 1. Положительная пара: (g_sub, g_super), где g_sub ⊆ g_super
        g_super = rng.choice(graphs)
        k = rng.randint(3, max(3, g_super.num_nodes - 1))
        chosen = rng.sample(range(g_super.num_nodes), k)
        g_sub = extract_induced_subgraph(g_super, chosen)
        pairs.append((g_sub, g_super))
        labels.append(1)

        # 2. Отрицательная пара:
        # 50% — перевёрнутая пара (g_super, g_sub): надграф НЕ является подграфом меньшего подграфа!
        # 50% — два разных графа (или больший подграф против меньшего графа)
        if rng.random() < 0.5:
            pairs.append((g_super, g_sub))
        else:
            g_a, g_b = rng.sample(graphs, 2)
            # Чтобы исключить случайное вложение, гарантируем |V(g_a)| > |V(g_b)| или разные графы
            if g_a.num_nodes < g_b.num_nodes:
                g_a, g_b = g_b, g_a
            pairs.append((g_a, g_b))
        labels.append(0)

    return pairs, torch.tensor(labels, dtype=torch.long)
```

---

## 4. Обучение и честная оценка качества (не только train loss!)

```python
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Batch

@torch.no_grad()
def evaluate_order_model(model, pairs, labels, batch_size=64, device="cpu"):
    model.eval()
    all_violations = []

    for i in range(0, len(pairs), batch_size):
        bp = pairs[i:i + batch_size]
        sub_b = Batch.from_data_list([p[0] for p in bp]).to(device)
        sup_b = Batch.from_data_list([p[1] for p in bp]).to(device)

        z_sub = model(sub_b.x, sub_b.edge_index, sub_b.batch)
        z_sup = model(sup_b.x, sup_b.edge_index, sup_b.batch)

        # Проверяем гарантию неотрицательности!
        assert (z_sub >= 0).all() and (z_sup >= 0).all(), "Эмбеддинги содержат отрицательные значения!"
        all_violations.append(order_violation(z_sub, z_sup).cpu())

    violations = torch.cat(all_violations).numpy()
    y_true = labels.numpy()
    # Меньшее нарушение E(sub, super) => выше вероятность класса 1 (подграф), поэтому берём -violations!
    auc = roc_auc_score(y_true, -violations)
    pos_mean = violations[y_true == 1].mean()
    neg_mean = violations[y_true == 0].mean()
    return auc, pos_mean, neg_mean
```

**Что проверять в логах обучения:**
1. `min(z) >= 0.0` (строгое соблюдение неотрицательности).
2. `pos_mean` (среднее $E(A, B)$ на положительных парах из `val`/`test`) стремится к `0.0`.
3. `neg_mean` на отрицательных парах заметно выше `pos_mean` (около `margin` или выше).
4. `Val/Test ROC-AUC` по `-E(A, B)` близок к `0.90–1.00`, и модель различает направленность: $E(A, B) \approx 0$, но $E(B, A) \gg 0$ при $A \subsetneq B$.

---

## 🎯 Студенческий чек-лист: Требования и типичные ошибки

> [!tip] На что обратить внимание при выполнении ДЗ 5
> 1. **[Неотрицательность гарантирована кодом]:** Не оставляйте голый `nn.Linear` в конце `forward` — примените `F.relu` или `F.softplus` и проверьте `assert (z >= 0).all()`.
> 2. **[Правильный порядок пары]:** Положительная пара — строго `(g_sub, g_super)`, и штраф считается как `ReLU(z_sub - z_super) ** 2` (в исходном ноутбуке порядок был перевёрнут!).
> 3. **[Настоящий GIN, а не переименованный GCN]:** Внутри `GINConv` обязан быть нелинейный 2-слойный `MLP` (`Linear -> BatchNorm1d -> ReLU -> Linear -> ReLU`), а не один линейный слой.
> 4. **[Pooling]:** `global_add_pool` для `GIN` и упорядоченных эмбеддингов методологически предпочтительнее `mean`, так как сохраняет информацию о кратности и размере графа.
> 5. **[Разделение по графам, а не по парам]:** Сначала поделите исходные графы на `train_graphs` / `val_graphs` / `test_graphs`, и только потом генерируйте пары внутри каждого сплита — иначе один и тот же надграф окажется и в train, и в test.
> 6. **[Сравнение с базовым GCN]:** Очень сильный плюс в отчёте — сравнить на одних и тех же тестовых парах `GCN + mean` (из ноутбука, с исправленным порядком и ReLU) против `GIN + add` по `ROC-AUC`, `pos_mean` и `neg_mean`.
