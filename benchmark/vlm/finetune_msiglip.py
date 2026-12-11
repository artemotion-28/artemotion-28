"""Fine-tune multilingual SigLIP (both towers) for ST1 and predict the dev input.

  --mode text        text tower only -> predictions_text.csv
  --mode multimodal  text and image towers, embeddings concatenated -> predictions_multimodal.csv

Trains on the train split. Early stopping uses 5% of the TRAIN paintings held
out (not the dev set, so dev scores are clean). Class weights are the square
root of inverse frequency, since ST1 ranks by macro-F1.

Output in outputs/msiglip/: predictions_<mode>.csv (official format),
probs_<mode>.csv.gz (eight probabilities per dev row), log_<mode>.json.

Usage:
  python3 finetune_msiglip.py --mode text
  python3 finetune_msiglip.py --mode multimodal
  python3 finetune_msiglip.py --mode multimodal --limit-train 512 --limit-dev 256 --epochs 1   # smoke test
"""
import argparse
import contextlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn

import common

INDEX = {e: i for i, e in enumerate(common.EMOTIONS)}


class Classifier(nn.Module):
    def __init__(self, name, mode):
        super().__init__()
        from transformers import AutoModel
        self.siglip = AutoModel.from_pretrained(name)
        self.mode = mode
        dim = self.siglip.config.text_config.projection_size if hasattr(self.siglip.config.text_config, "projection_size") \
            else self.siglip.config.text_config.hidden_size
        width = dim * (2 if mode == "multimodal" else 1)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(width, len(common.EMOTIONS)))

    def forward(self, input_ids, pixel_values=None):
        parts = [nn.functional.normalize(self.siglip.get_text_features(input_ids=input_ids), dim=-1)]
        if self.mode == "multimodal":
            parts.append(nn.functional.normalize(self.siglip.get_image_features(pixel_values=pixel_values), dim=-1))
        return self.head(torch.cat(parts, dim=-1) * 10.0)


def pixel_table(names, processor):
    """Preprocess every image once; returns (tensor, name -> row)."""
    names = sorted(set(names))
    out = []
    for start in range(0, len(names), 64):
        images = [Image.open(os.path.join(common.IMAGES, n)).convert("RGB") for n in names[start:start + 64]]
        out.append(processor(images=images, return_tensors="pt")["pixel_values"])
    return torch.cat(out), {n: i for i, n in enumerate(names)}


def batches(frame, size, shuffle, rng):
    order = rng.permutation(len(frame)) if shuffle else np.arange(len(frame))
    for start in range(0, len(frame), size):
        yield frame.iloc[order[start:start + size]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["text", "multimodal"])
    parser.add_argument("--model", default="google/siglip-base-patch16-256-multilingual")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5, help="encoders")
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-dev", type=int, default=None)
    args = parser.parse_args()

    from transformers import AutoImageProcessor, AutoTokenizer
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out_dir = os.path.join(common.RESULTS, "msiglip" + ("_smoke" if args.limit_train else ""))
    os.makedirs(out_dir, exist_ok=True)

    df = common.annotations()
    df = df[df["split"] == "train"].assign(label=lambda d: d["emotion"].map(INDEX))
    paintings = np.array(sorted(df["painting"].unique()))
    held = set(rng.choice(paintings, size=max(1, len(paintings) // 20), replace=False))
    train, early = df[~df["painting"].isin(held)], df[df["painting"].isin(held)]
    dev = pd.read_csv(common.DEV_INPUT["st1"])
    if args.limit_train:
        train, early = train.sample(args.limit_train, random_state=0), early.sample(min(len(early), args.limit_train // 4), random_state=0)
    if args.limit_dev:
        dev = dev.head(args.limit_dev)
    print("train {}  early-stop {}  dev {}  mode {}".format(len(train), len(early), len(dev), args.mode))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokens = lambda captions: tokenizer(list(captions.astype(str)), padding="max_length", truncation=True,
                                        max_length=args.max_length, return_tensors="pt")["input_ids"]
    pixels = index = None
    if args.mode == "multimodal":
        pixels, index = pixel_table(list(train["image_name"]) + list(early["image_name"]) + list(dev["image"].str.strip()),
                                    AutoImageProcessor.from_pretrained(args.model))

    model = Classifier(args.model, args.mode).to(device)
    counts = np.bincount(train["label"], minlength=8).astype(float)
    weights = torch.tensor((counts.sum() / np.maximum(counts, 1)) ** 0.5, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=(weights / weights.mean()).to(device))
    optimiser = torch.optim.AdamW([{"params": model.siglip.parameters(), "lr": args.lr},
                                   {"params": model.head.parameters(), "lr": args.head_lr}], weight_decay=0.01)
    steps = args.epochs * ((len(train) + args.batch_size - 1) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=[args.lr, args.head_lr], total_steps=steps,
                                                    pct_start=0.06, anneal_strategy="linear")
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device == "cuda" else contextlib.nullcontext

    def run(frame, image_column, shuffle=False, train_mode=False):
        model.train(train_mode)
        outputs = []
        for batch in batches(frame, args.batch_size, shuffle, rng):
            ids = tokens(batch["caption"]).to(device)
            pv = pixels[[index[n] for n in batch[image_column].str.strip()]].to(device) if pixels is not None else None
            with torch.set_grad_enabled(train_mode), autocast():
                logits = model(ids, pv)
            if train_mode:
                loss = loss_fn(logits.float(), torch.tensor(batch["label"].to_numpy(), device=device))
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
                scheduler.step()
            else:
                outputs.append(torch.softmax(logits.float(), -1).cpu().numpy())
        return None if train_mode else np.concatenate(outputs)

    log, best, best_state, bad, start = [], -1.0, None, 0, time.time()
    for epoch in range(args.epochs):
        run(train, "image_name", shuffle=True, train_mode=True)
        f1 = f1_score(early["label"], run(early, "image_name").argmax(1), average="macro")
        log.append({"epoch": epoch + 1, "early_stop_macro_f1": round(float(f1), 4), "minutes": round((time.time() - start) / 60, 1)})
        print(log[-1], flush=True)
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad > args.patience:
                break
    model.load_state_dict(best_state)

    probs = run(dev, "image")
    run_name = "text" if args.mode == "text" else "multimodal"
    pd.DataFrame({"id": dev["id"], "label": [common.EMOTIONS[i] for i in probs.argmax(1)]}).to_csv(
        os.path.join(out_dir, "predictions_{}.csv".format(run_name)), index=False)
    frame = pd.DataFrame(probs.round(6), columns=["p_" + e for e in common.EMOTIONS])
    frame.insert(0, "id", dev["id"].to_numpy())
    frame.to_csv(os.path.join(out_dir, "probs_{}.csv.gz".format(run_name)), index=False, compression="gzip")
    with open(os.path.join(out_dir, "log_{}.json".format(run_name)), "w") as handle:
        json.dump({"args": vars(args), "epochs": log, "best_early_stop_macro_f1": round(float(best), 4),
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else device}, handle, indent=1)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
