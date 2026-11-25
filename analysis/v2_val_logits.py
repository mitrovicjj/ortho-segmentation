"""Logiti finalnih v2 modela na val skupu, izračunati na CPU-u (bez treninga).

Izlaz: `outputs/analysis/v2_val_logits_seed{42,123}.npy`, oblik (221, 5, 160, 160), float32, u izlaznoj rezoluciji
SegFormer-a (1/4 ulaza). Traje oko 2 min po seed-u na 8 jezgara. Test skup se ne čita.

    python -m analysis.v2_val_logits
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from analysis.common import LARGE, SEEDS, TRAIN_V2, V2, r, save_result

# arhitektura SegFormer-B1, ista kao nvidia/segformer-b1-finetuned-ade-512-512, sa glavom od 5 klasa
B1 = dict(num_labels=5, hidden_sizes=[64, 128, 320, 512], depths=[2, 2, 2, 2], num_attention_heads=[1, 2, 5, 8],
          sr_ratios=[8, 4, 2, 1], decoder_hidden_size=256)


class SegWrap(nn.Module):
    # isti omotač kao u notebooku treninga: normalizacija je dio modela (vrijednosti dolaze iz checkpointa)
    def __init__(self):
        super().__init__()
        self.hf = SegformerForSemanticSegmentation(SegformerConfig(**B1))
        self.register_buffer("mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("std", torch.ones(1, 3, 1, 1))

    def forward(self, x):
        return self.hf(pixel_values=(x - self.mean) / self.std).logits


def main():
    torch.set_num_threads(8)
    LARGE.mkdir(parents=True, exist_ok=True)
    patches = pd.read_csv(V2 / "patches.csv", dtype={"patch_id": str})
    val = patches[patches.split == "val"].reset_index(drop=True)
    summary = {}
    for seed in SEEDS:
        model = SegWrap()
        state = torch.load(TRAIN_V2 / f"seed{seed}" / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        logits, t0 = [], time.time()
        with torch.no_grad():
            for i in range(0, len(val), 4):
                xs = [np.load(V2 / f) for f in val.image_file.iloc[i:i + 4]]
                x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float() / 255.0
                logits.append(model(x).numpy().astype(np.float32))
        arr = np.concatenate(logits)
        np.save(LARGE / f"v2_val_logits_seed{seed}.npy", arr)
        summary[seed] = dict(shape=list(arr.shape), seconds=r(time.time() - t0, 1))
        print(f"seed {seed}: {arr.shape} za {time.time() - t0:.0f} s", flush=True)
    summary["patch_ids_in_order"] = "val redoslijed iz outputs/dataset_v2/patches.csv"
    save_result("v2_val_logits", summary, __file__,
                [V2 / "patches.csv", *[TRAIN_V2 / f"seed{s}" / "best.pt" for s in SEEDS]])


if __name__ == "__main__":
    main()
