import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from model import TransformerClassifier


PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
PAD_IDX = 0
UNK_IDX = 1


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_tsv(path: str) -> List[Tuple[int, str]]:
    samples: List[Tuple[int, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            label = int(row["label"])
            text = row["text"].strip()
            if text:
                samples.append((label, text))
    return samples


def tokenize_char(text: str) -> List[str]:
    return [ch for ch in text.strip() if not ch.isspace()]


def build_vocab(samples: List[Tuple[int, str]], min_freq: int = 1) -> Dict[str, int]:
    freq: Dict[str, int] = {}
    for _, text in samples:
        for token in tokenize_char(text):
            freq[token] = freq.get(token, 0) + 1

    vocab = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    for token, count in sorted(freq.items(), key=lambda x: (-x[1], x[0])):
        if count >= min_freq and token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def encode_text(text: str, vocab: Dict[str, int], max_len: int) -> Tuple[List[int], List[int]]:
    tokens = tokenize_char(text)
    token_ids = [vocab.get(t, UNK_IDX) for t in tokens[:max_len]]

    attention_mask = [1] * len(token_ids)
    if len(token_ids) < max_len:
        pad_len = max_len - len(token_ids)
        token_ids.extend([PAD_IDX] * pad_len)
        attention_mask.extend([0] * pad_len)

    return token_ids, attention_mask


class SentimentDataset(Dataset):
    def __init__(self, samples: List[Tuple[int, str]], vocab: Dict[str, int], max_len: int):
        self.labels: List[int] = []
        self.input_ids: List[List[int]] = []
        self.attention_masks: List[List[int]] = []

        for label, text in samples:
            ids, mask = encode_text(text, vocab, max_len)
            self.labels.append(label)
            self.input_ids.append(ids)
            self.attention_masks.append(mask)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_masks[idx], dtype=torch.long),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def evaluate(model: nn.Module, dataloader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            preds = torch.argmax(logits, dim=-1)
            total_correct += (preds == labels).sum().item()
            total_count += labels.size(0)

    avg_loss = total_loss / max(total_count, 1)
    acc = total_correct / max(total_count, 1)
    return avg_loss, acc


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_samples = read_tsv(args.train_path)
    test_samples = read_tsv(args.test_path)

    vocab = build_vocab(train_samples, min_freq=1)

    train_dataset = SentimentDataset(train_samples, vocab, args.max_len)
    test_dataset = SentimentDataset(test_samples, vocab, args.max_len)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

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

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = ckpt_dir / "vocab.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    best_acc = -1.0
    best_path = ckpt_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total_count += labels.size(0)

        train_loss = total_loss / max(total_count, 1)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | "
            f"test_loss={test_loss:.4f} | test_acc={test_acc:.4f}"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), best_path)

    print(f"Best test accuracy: {best_acc:.4f}")
    print(f"Best checkpoint: {best_path}")


def load_model_and_vocab(args, device: torch.device):
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    vocab_path = ckpt_path.parent / "vocab.json"
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocab file not found: {vocab_path}")

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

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

    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, vocab


def run_eval(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab = load_model_and_vocab(args, device)

    samples = read_tsv(args.test_path)
    dataset = SentimentDataset(samples, vocab, args.max_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = evaluate(model, loader, criterion, device)
    print(f"Eval | test_loss={test_loss:.4f} | test_acc={test_acc:.4f}")


def run_predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab = load_model_and_vocab(args, device)

    ids, mask = encode_text(args.text, vocab, args.max_len)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attention_mask = torch.tensor([mask], dtype=torch.long, device=device)

    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=-1)[0]
        pred = int(torch.argmax(probs).item())

    label_name = "正面" if pred == 1 else "负面"
    print(f"Text: {args.text}")
    print(f"Prediction: {pred} ({label_name})")
    print(f"Probabilities: negative={probs[0]:.4f}, positive={probs[1]:.4f}")


def get_args():
    parser = argparse.ArgumentParser(description="Minimal Transformer sentiment classification")
    parser.add_argument("--mode", type=str, default="eval", choices=["train", "eval", "predict"])
    parser.add_argument("--train_path", type=str, default="data/train.tsv")
    parser.add_argument("--test_path", type=str, default="data/test.tsv")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--ckpt", type=str, default="checkpoints/best.pt")
    parser.add_argument("--text", type=str, default="这个产品很好用，我很满意")

    parser.add_argument("--max_len", type=int, default=32)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--d_ff", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main():
    args = get_args()

    if args.mode == "train":
        train(args)
    elif args.mode == "eval":
        run_eval(args)
    else:
        run_predict(args)


if __name__ == "__main__":
    main()
