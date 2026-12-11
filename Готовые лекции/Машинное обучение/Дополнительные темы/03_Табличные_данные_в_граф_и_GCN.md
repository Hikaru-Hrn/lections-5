---
date: 11-12-2026
topic: "Преобразование табличных данных (make_blobs) в граф близости (k-NN / ε-граф), сборка объекта Data с масками train/val/test и обучение двухслойной GCN в PyTorch Geometric"
tags:
  - машинное_обучение
  - gcn
  - knn_граф
  - табличные_данные
  - pytorch_geometric
  - дополнительные_темы
  - obsidian
---

# Преобразование табличных данных в граф и обучение GCN

> [!info] Источники и границы конспекта
> Архитектура [[GCN]], формула симметричной нормировки и цикл обучения опираются на главу 5 `GNcourseBook/GNcourseBook.pdf` и конспекты [[2026.10.05]], [[2026.10.19]].
> **Внешний блок (вне книги и лекций):** способы построения графа из табличного облака точек (`kneighbors_graph`, `radius_neighbors_graph`, `knn_graph`) и ручное создание стратифицированных булевых масок `train_mask` / `val_mask` / `test_mask` дополнены по стандартному стеку `scikit-learn` и `PyTorch Geometric`, так как в лекционных материалах этого этапа нет. Материал закрывает **ДЗ 3**.

### 💡 Ключевой понятийный аппарат (Glossary)

* **[[make_blobs]]:** Генератор синтетических изотропных гауссовых кластеров из `sklearn.datasets` (обратите внимание: модуль называется `sklearn.datasets`, во множественном числе, а не `sklearn.dataset`).
* **[[Граф близости]] (Proximity Graph):** Граф, построенный по матрице признаков $X \in \mathbb{R}^{N \times F}$, где вершины — объекты датасета, а рёбра соединяют похожие (близкие по расстоянию) объекты.
* **[[k-NN граф]]:** Граф, в котором каждая вершина соединяется с $k$ ближайшими к ней соседями по метрике расстояния (обычно евклидовой или косинусной).
* **[[ε-граф]] (Radius Graph):** Граф, в котором ребро $(u, v)$ проводится тогда и только тогда, когда расстояние $\|x_u - x_v\|_2 \le \varepsilon$.
* **[[Гомофилия]] (Homophily):** Свойство графа, при котором соединённые ребром вершины чаще всего принадлежат одному классу. Для `GCN` гомофилия критически полезна, потому что свёртка усредняет признаки соседей.
* **[[COO-формат]] (`edge_index`):** Разреженное представление списка рёбер в PyTorch Geometric: тензор `torch.long` формы `[2, E]`, где первая строка — источники, вторая — приёмники.
* **[[Трансдуктивное обучение]]:** Режим, в котором граф (признаки `x` и рёбра `edge_index`) доступен целиком, а функция потерь считается только по `train_mask`.

---

## 1. Зачем и как превращать табличные данные в граф

В обычной таблице объекты $(x_i, y_i)$ считаются независимыми. Но в задачах вроде `make_blobs` (или геоданных, изображений, текстов) точки в пространстве признаков образуют плотные сгустки: **соседние точки почти всегда имеют одинаковую метку класса** (высокая [[Гомофилия|гомофилия]]).

Построение графа близости переводит табличную задачу в задачу **классификации узлов (node classification)**, после чего `GCNConv` сглаживает шум в признаках каждой точки за счёт усреднения с соседями:

```mermaid
flowchart LR
    D["make_blobs: X (1000, 2), y (1000,)"] --> S["Скейлинг признаков (StandardScaler по train)"]
    S --> G["Граф близости: k-NN или ε-граф"]
    G --> Sym["Симметризация + удаление self-loops -> edge_index [2, E]"]
    Sym --> PyG["torch_geometric.data.Data(x, edge_index, y, masks)"]
    PyG --> GCN["GCNConv(2 -> H) -> ReLU -> GCNConv(H -> 3)"]
    GCN --> Eval["Train / Val / Test + classification_report"]
```

### Сравнение способов построения графа из `X`

| Метод | Инструмент | Как строит рёбра | Плюсы | Подводные камни |
|---|---|---|---|---|
| **k-NN граф** | `sklearn.neighbors.kneighbors_graph` или `torch_geometric.nn.knn_graph` | Каждая точка соединяется с $k$ ближайшими соседями | Автоматически подстраивается под разную плотность кластеров; нет изолированных вершин | Исходный k-NN граф **направленный** (если $v$ в топ-$k$ у $u$, не факт что $u$ в топ-$k$ у $v$) — нужна симметризация! |
| **$\varepsilon$-граф (radius)** | `sklearn.neighbors.radius_neighbors_graph` | Ребро, если $\|x_u - x_v\|_2 \le \varepsilon$ | Сразу симметричный; рёбра отражают реальный геометрический радиус | Сложно подобрать $\varepsilon$: при малом появятся изолированные вершины, при большом граф станет почти полным |
| **Взвешенный k-NN / RBF** | $w_{uv} = \exp\left(-\frac{\|x_u - x_v\|^2}{2\sigma^2}\right)$ | Близкие соседи получают больший `edge_weight` | Мягко снижает влияние «пограничных» рёбер между разными кластерами | Нужно передавать `edge_weight` в `GCNConv(x, edge_index, edge_weight)` |

> [!warning] Не стройте граф по меткам `y`!
> Иногда студенты по ошибке соединяют вершины с одинаковым `y` (или добавляют `y` в матрицу расстояний). Это **100% утечка целевой переменной**: модель просто переносит метку по рёбрам и покажет фейковую точность 1.0, не умея работать на новых данных. Граф обязан строиться **исключительно по признакам `X`**.

---

## 2. Практика: построение графа и объекта `Data` (внешний блок)

### 2.1. Генерация датасета и построение симметричного k-NN графа

```python
import numpy as np
import torch
from sklearn.datasets import make_blobs
from sklearn.neighbors import kneighbors_graph
from torch_geometric.data import Data
from torch_geometric.utils import remove_self_loops, to_undirected

# 1. Генерируем 1000 2D-точек из 3 кластеров (фиксируем random_state для воспроизводимости)
X, y = make_blobs(n_samples=1000, n_features=2, centers=3, random_state=42)
# X: (1000, 2), float64; y: (1000,), int64 со значениями {0, 1, 2}

# 2. Строим разреженную матрицу смежности k-NN графа (include_self=False убирает петли)
k = 10
A_knn = kneighbors_graph(X, n_neighbors=k, mode="connectivity", include_self=False)

# 3. Переводим scipy.sparse в COO-формат PyG: edge_index shape [2, E]
coo = A_knn.tocoo()
edge_index = torch.tensor(
    np.vstack([coo.row, coo.col]), dtype=torch.long
)

# 4. Делаем граф неориентированным (убираем асимметрию k-NN и дубликаты рёбер)
edge_index = to_undirected(edge_index, num_nodes=X.shape[0])
edge_index, _ = remove_self_loops(edge_index)
```

**Альтернатива для $\varepsilon$-графа (если нужен порог расстояния):**

```python
from sklearn.neighbors import radius_neighbors_graph

# Порог можно оценить по квантилю попарных расстояний, а не «с потолка»
A_eps = radius_neighbors_graph(X, radius=1.5, mode="connectivity", include_self=False)
coo_eps = A_eps.tocoo()
edge_index_eps = torch.tensor(np.vstack([coo_eps.row, coo_eps.col]), dtype=torch.long)
```

**Проверка качества построенного графа до обучения:**

```python
data_check = Data(
    x=torch.tensor(X, dtype=torch.float32),
    edge_index=edge_index,
    y=torch.tensor(y, dtype=torch.long),
)

# Доля рёбер, соединяющих узлы одного класса (homophily ratio — только для диагностики!)
src, dst = data_check.edge_index
homophily = (data_check.y[src] == data_check.y[dst]).float().mean().item()

print(f"Nodes: {data_check.num_nodes}, Directed edges: {data_check.num_edges}")
print(f"Avg degree: {data_check.num_edges / data_check.num_nodes:.2f}")
print(f"Isolated nodes: {data_check.has_isolated_nodes()}")
print(f"Homophily ratio: {homophily:.4f}")
```

> [!tip] Как выбрать разумное $k$ для k-NN графа на 1000 точках
> * Слишком малое $k$ ($1\text{–}2$) → граф распадается на много мелких компонент, сообщения плохо распространяются.
> * Слишком большое $k$ ($100+$) → появляется много «межкластерных» рёбер (падает гомофилия), граф становится плотным, а `GCN` начинает **переглаживать** (over-smoothing) границы между кластерами.
> * Хороший стартовый диапазон для $N=1000$: $k \in \{5, 8, 10, 15, 20\}$ (выбор делается по `val_mask`, а не по тесту!).

### 2.2. Создание стратифицированных масок `train_mask`, `val_mask`, `test_mask` и масштабирование `X`

У самодельного графа нет встроенных масок, как у `Cora`. Нужно сгенерировать их вручную, сохраняя баланс классов (`stratify=y`), и **обучать `StandardScaler` только на `train_mask`**:

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

num_nodes = X.shape[0]
indices = np.arange(num_nodes)

# Делим 60% train / 20% val / 20% test со стратификацией по классам
train_idx, temp_idx = train_test_split(
    indices, test_size=0.4, stratify=y, random_state=42
)
val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.5, stratify=y[temp_idx], random_state=42
)

train_mask = torch.zeros(num_nodes, dtype=torch.bool)
val_mask = torch.zeros(num_nodes, dtype=torch.bool)
test_mask = torch.zeros(num_nodes, dtype=torch.bool)
train_mask[train_idx] = True
val_mask[val_idx] = True
test_mask[test_idx] = True

# Масштабируем признаки без утечки статистик val/test
scaler = StandardScaler()
X_scaled = X.copy()
X_scaled[train_idx] = scaler.fit_transform(X[train_idx])
X_scaled[val_idx] = scaler.transform(X[val_idx])
X_scaled[test_idx] = scaler.transform(X[test_idx])

# ВАЖНО: при масштабировании признаков стройте k-NN граф по X_scaled!
data = Data(
    x=torch.tensor(X_scaled, dtype=torch.float32),  # shape: [1000, 2]
    edge_index=edge_index,                          # shape: [2, E]
    y=torch.tensor(y, dtype=torch.long),            # shape: [1000]
    train_mask=train_mask,                          # 600 True
    val_mask=val_mask,                              # 200 True
    test_mask=test_mask,                            # 200 True
)
```

| Тензор в `data` | Shape | Тип (`dtype`) | Назначение |
|---|---:|---|---|
| `data.x` | `[1000, 2]` | `torch.float32` | Координаты 2D-точек после масштабирования |
| `data.edge_index` | `[2, E]` | `torch.long` | Двунаправленные рёбра k-NN графа |
| `data.y` | `[1000]` | `torch.long` | Истинные классы `0, 1, 2` |
| `train_mask` / `val_mask` / `test_mask` | `[1000]` | `torch.bool` | Непересекающиеся разбиения узлов |

---

## 3. Архитектура GCN, обучение и диагностика ошибок

Модель полностью соответствует разобранной в [[2026.10.19]] двухслойной [[GCN]], только вместо `1433 -> 16 -> 7` (Cora) здесь вход `2`, а выход `3`:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class BlobsGCN(nn.Module):
    def __init__(self, in_channels=2, hidden_channels=16, num_classes=3, dropout=0.2):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index)                        # [1000, 16]
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.conv2(h, edge_index)                   # [1000, 3]
        return logits                                        # сырые logits для CrossEntropyLoss
```

> [!info] Контракт loss-функции (как в [[2026.10.19]] и [[2026.11.02]])
> * Возвращаете сырые `logits` → используйте `nn.CrossEntropyLoss()`.
> * Возвращаете `F.log_softmax(logits, dim=1)` → используйте `nn.NLLLoss()`.
>
> Учитывайте, что на 2D-признаках (`make_blobs`) `dropout=0.5` на первом слое бывает избыточен; `0.0–0.2` и `weight_decay=5e-4` обычно работают стабильнее.

**Обучение с сохранением лучшего checkpoint по `val_mask` и честным тестом:**

```python
from sklearn.metrics import classification_report

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BlobsGCN(in_channels=2, hidden_channels=16, num_classes=3, dropout=0.2).to(device)
data = data.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
criterion = nn.CrossEntropyLoss()

best_val_acc, best_state = 0.0, None

for epoch in range(1, 201):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            val_out = model(data.x, data.edge_index)
            val_pred = val_out[data.val_mask].argmax(dim=1)
            val_acc = (val_pred == data.y[data.val_mask]).float().mean().item()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    pred = model(data.x, data.edge_index).argmax(dim=1)

print(classification_report(
    data.y[data.test_mask].cpu().numpy(),
    pred[data.test_mask].cpu().numpy(),
    digits=4,
))
```

### Полезная проверка и визуализация для отчёта по ДЗ 3

Так как `X` двумерный (`n_features=2`), вы можете напрямую отобразить построенный граф в исходных координатах `(X[:, 0], X[:, 1])` — без `spring_layout` и без `PCA`!

```python
import matplotlib.pyplot as plt
import networkx as nx
from torch_geometric.utils import to_networkx

G_vis = to_networkx(data.cpu(), to_undirected=True)
pos = {i: (X[i, 0], X[i, 1]) for i in range(len(X))}

pred_np = pred.cpu().numpy()
test_idx_np = data.test_mask.cpu().numpy()
errors = test_idx_np & (pred_np != y)

plt.figure(figsize=(8, 6))
nx.draw_networkx_edges(G_vis, pos, alpha=0.08, width=0.4)
plt.scatter(X[:, 0], X[:, 1], c=pred_np, cmap="tab10", s=14, alpha=0.8)
if errors.any():
    plt.scatter(X[errors, 0], X[errors, 1], facecolors="none", edgecolors="red", s=90, linewidths=1.8, label="Ошибки на test")
    plt.legend()
plt.title("Граф make_blobs и предсказания GCN")
plt.show()
```

> [!tip] Интересный эксперимент для углубления (если кластеры легко разделяются)
> По умолчанию `make_blobs(..., cluster_std=1.0)` создаёт далеко разнесённые кластеры, где accuracy близка к `1.00`. Чтобы реально увидеть работу гиперпараметров (`k` соседей, глубины GCN и эффекта over-smoothing), попробуйте увеличить `cluster_std=2.5` или `3.5` (перекрывающиеся кластеры) и сравнить `GCN` при разном $k$ с обычным `MLP` (без графа).

---

## 🎯 Студенческий чек-лист: Требования и типичные ошибки

> [!tip] На что обратить внимание при выполнении ДЗ 3
> 1. **[Опечатка в импорте из условия]:** Пишите `from sklearn.datasets import make_blobs`, а не `sklearn.dataset`.
> 2. **[Типы тензоров PyG]:** `data.x` должен быть `torch.float32` (а не `float64` из NumPy!), `data.edge_index` и `data.y` — `torch.long`, маски — `torch.bool`.
> 3. **[Симметризация k-NN графа]:** `kneighbors_graph` по умолчанию даёт направленный граф; применяйте `to_undirected(edge_index)` и убирайте дубликаты/самопетли (т.к. `GCNConv` сам добавляет self-loops).
> 4. **[Никакой утечки `y` в граф]:** Рёбра строятся строго по расстояниям между `X`, а не по меткам `y`.
> 5. **[Разбиение на train/val/test]:** Лосс считается только по `train_mask`, подбор модели/эпох — по `val_mask`, финальные метрики (`classification_report`) — только по `test_mask`.
> 6. **[Визуализация в реальных координатах]:** Поскольку `n_features=2`, используйте `pos = {i: X[i]}` — так сразу видно и структуру построенных рёбер, и все ошибочные точки на границе кластеров.
