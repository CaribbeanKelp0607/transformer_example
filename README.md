# 极简 Transformer 情感分析（从零实现）

这个示例演示如何用 PyTorch 手写一个最小可运行的 Transformer 编码器模型，完成中文二分类情感分析。

- 模型: Encoder-only Transformer（手写多头自注意力 + FFN + 残差 + LayerNorm）
- 数据: 本地 TSV（无需外部下载）
- 任务: 二分类情感分析（0=负面, 1=正面）

## 目录结构

```text
.
├─ model.py
├─ train.py
├─ requirements.txt
└─ data/
   ├─ train.tsv
   └─ test.tsv
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 训练

```bash
python train.py --mode train --train_path data/train.tsv --test_path data/test.tsv
```

训练后会在 `checkpoints/` 下保存：
- `best.pt`（最佳模型）
- `vocab.json`（词表）

## 评估

```bash
python train.py --mode eval --test_path data/test.tsv --ckpt checkpoints/best.pt
```

## 预测

```bash
python train.py --mode predict --text "这个产品很好用，我很满意" --ckpt checkpoints/best.pt
python train.py --mode predict --text "太差了，再也不会买了" --ckpt checkpoints/best.pt
```

## 三条核心命令分别做什么

### 1) 训练命令

```bash
python train.py --mode train --train_path data/train.tsv --test_path data/test.tsv
```

作用：
- 使用 `data/train.tsv` 训练模型。
- 每轮训练后在 `data/test.tsv` 上做一次验证，输出 `train_loss`、`test_loss`、`test_acc`。
- 在 `checkpoints/` 下保存：
  - `best.pt`：测试集准确率最高时的模型参数。
  - `vocab.json`：根据训练集构建的词表。

### 2) 评估命令

```bash
python train.py --mode eval --test_path data/test.tsv --ckpt checkpoints/best.pt
```

作用：
- 不进行训练，只加载已有模型 `checkpoints/best.pt`。
- 在 `data/test.tsv` 上计算并输出 `test_loss` 和 `test_acc`。

### 3) 预测命令

```bash
python train.py --mode predict --text "这个产品很好用，我很满意" --ckpt checkpoints/best.pt
```

作用：
- 不进行训练，只加载 `checkpoints/best.pt`。
- 对单句文本做情感分类，输出：
  - 预测标签（`1=正面`，`0=负面`）
  - 两类概率（negative / positive）

## 可调超参数（默认值）

- `--max_len 32`
- `--d_model 128`
- `--num_heads 4`
- `--num_layers 1`
- `--d_ff 256`
- `--dropout 0.1`
- `--batch_size 32`
- `--lr 1e-3`
- `--epochs 15`
- `--seed 42`

## 问答汇总（本项目讲解）

### Q1: `python train.py --mode train --train_path data/train.tsv --test_path data/test.tsv`、`python train.py --mode eval --test_path data/test.tsv --ckpt checkpoints/best.pt`、`python train.py --mode predict --text "这个产品很好用，我很满意" --ckpt checkpoints/best.pt` 这三条命令分别做什么？

**A：**
1. `--mode train`：训练模型；每轮在测试集验证；保存 `checkpoints/best.pt` 和 `checkpoints/vocab.json`。
2. `--mode eval`：只评估，不训练；加载 `best.pt` 在测试集上输出 `test_loss/test_acc`。
3. `--mode predict`：只预测，不训练；对单句文本输出类别和概率。

---

### Q2: `vocab = build_vocab(train_samples, min_freq=1)` 是什么意思？

**A：**
- 用训练集 `train_samples` 构建词表（当前是字级 token）。
- `min_freq=1` 表示出现 1 次也保留，不过滤低频字。
- 结果是 token 到 id 的映射（如 `[PAD]->0`, `[UNK]->1`）。

---

### Q3: 为什么要做词表处理？

**A：**
- 模型只能接收数字，不能直接处理文本。
- 词表把文本稳定映射到 id，保证训练/评估/预测一致。
- 词表包含 `[PAD]` 和 `[UNK]`，用于补齐与未登录词处理。
- 只用训练集建词表可避免数据泄漏。

---

### Q4: 这段代码的作用是什么？
```python
vocab = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
for token, count in sorted(freq.items(), key=lambda x: (-x[1], x[0])):
    if count >= min_freq and token not in vocab:
        vocab[token] = len(vocab)
```

**A：**
- 先固定特殊 token：`[PAD]=0`, `[UNK]=1`。
- 按“频次降序 + 字典序”遍历 token，保证词表构建可复现。
- 满足 `count >= min_freq` 的 token 才加入词表，并分配新 id。

---

### Q5: 上面统计频次是不是没用？
```python
freq: Dict[str, int] = {}
for _, text in samples:
    for token in tokenize_char(text):
        freq[token] = freq.get(token, 0) + 1
```

**A：**
有用：
- 用于 `min_freq` 过滤低频 token。
- 用于排序（高频优先）以保证词表稳定构建。
- 当前 `min_freq=1` 时主要用于排序和保留后续调参空间。

---

### Q6: 这两行代码的作用是什么？
```python
train_dataset = SentimentDataset(train_samples, vocab, args.max_len)
test_dataset = SentimentDataset(test_samples, vocab, args.max_len)
```

**A：**
- 把原始样本转换为可训练的数据集对象。
- 完成文本编码、截断/补齐、mask 生成与标签整理。
- `train_dataset` 用于训练，`test_dataset` 用于评估。

---

### Q7: 这两行 DataLoader 的作用是什么？
```python
train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
```

**A：**
- DataLoader 把 Dataset 变成可批量迭代的数据流。
- 训练集 `shuffle=True`：每轮打乱，提升训练稳定性。
- 测试集 `shuffle=False`：评估顺序固定，便于复现与排查。

---

### Q8: 这段模型初始化代码的作用是什么？
```python
model = TransformerClassifier(
    vocab_size=len(vocab),
    num_classes=2,
    max_len=args.max_len,
    d_model=args.d_model,
    num_heads=args.num_heads,
    num_layers=args.num_layers,
    d_ff=args.d_ff,
    dropout=args.dropout,
    pad_idx=PAD_IDX,
).to(device)
```

**A：**
- 按给定超参数实例化 Transformer 分类模型。
- `vocab_size` 决定 embedding 大小，`num_classes=2` 表示二分类。
- `.to(device)` 把模型放到 CPU/GPU，和输入张量保持同一设备。

---

### Q9: 这两行代码的作用是什么？
```python
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
```

**A：**
- `criterion`：分类损失函数，衡量预测与标签差距。
- `optimizer`：参数更新器（Adam），根据梯度更新模型。
- `lr` 控制步长，`weight_decay` 是 L2 正则，帮助抑制过拟合。

---

### Q10: `torch.optim.Adam` 是什么，作用是什么？

**A：**
- 它是 PyTorch 的优化器类（不是普通函数）。
- 在 `loss.backward()` 后，通过 `optimizer.step()` 更新参数。
- 相比基础 SGD，Adam 常见特点是收敛较快、训练更稳定。

---

### Q11: 这段 checkpoint/vocab 代码的作用是什么？
```python
ckpt_dir = Path(args.ckpt_dir)
ckpt_dir.mkdir(parents=True, exist_ok=True)
vocab_path = ckpt_dir / "vocab.json"
with open(vocab_path, "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False, indent=2)

best_acc = -1.0
best_path = ckpt_dir / "best.pt"
```

**A：**
- 创建 checkpoint 目录（不存在就新建）。
- 保存训练词表到 `vocab.json`，确保评估/预测编码一致。
- 初始化最优准确率 `best_acc`，并定义最佳模型路径 `best.pt`。

---

### Q12: `best.pt` 是什么文件，保存了什么？

**A：**
- `best.pt` 是训练中“测试准确率最高”时保存的模型权重文件。
- 保存内容是 `model.state_dict()`（各层参数张量）。
- 不包含优化器状态、epoch 计数等训练过程状态。

---

### Q13: 这段训练循环代码的作用是什么？

**A：**
- 外层按 epoch 训练；内层按 batch 前向/反向/更新参数。
- 每轮结束计算 `train_loss` 并在测试集评估 `test_loss/test_acc`。
- 当 `test_acc` 变好时覆盖保存 `best.pt`。

---

### Q14: `TransformerClassifier.forward(...)` 在工程里没用到吗？

**A：**
有用，而且是核心路径：
- 训练调用：`train.py` 中 `model(input_ids, attention_mask)`。
- 评估调用：`evaluate(...)` 内部同样调用 `model(...)`。
- 预测调用：`run_predict(...)` 也调用 `model(...)`。

---

### Q15: 为什么没看到 `forward` 被直接调用，却会自动执行？

**A：**
- 在 PyTorch 中，`nn.Module` 实现了 `__call__`。
- 你写 `model(...)` 时，本质走 `model.__call__(...)`，它内部会调用 `forward(...)`。
- 所以通常不手写 `model.forward(...)`，直接 `model(...)` 就会触发前向计算。
