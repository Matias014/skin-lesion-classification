import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42


def dhash(path, size=16):
    img = Image.open(path).convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    a = np.asarray(img, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def remove_duplicates(df, img_dir, max_dist=10):
    hashes = np.array([dhash(os.path.join(img_dir, i)) for i in df["img_id"]], dtype=np.float32)
    dist = hashes @ (1 - hashes).T + (1 - hashes) @ hashes.T
    i_idx, j_idx = np.where(np.triu(dist <= max_dist, k=1))

    labels = df["diagnostic"].values
    reasons = {}
    for i, j in zip(i_idx, j_idx):
        if labels[i] != labels[j]:
            reasons[i] = "sprzeczne etykiety"
            reasons[j] = "sprzeczne etykiety"
        else:
            reasons.setdefault(j, "kopia")

    removed = df.iloc[list(reasons)].assign(reason=list(reasons.values()))
    kept = df.drop(df.index[list(reasons)]).reset_index(drop=True)
    return kept, removed


def make_split(df):
    df = df.copy()

    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    rest_idx, test_idx = next(sgkf.split(df, df["diagnostic"], groups=df["patient_id"]))
    rest = df.iloc[rest_idx]

    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(sgkf.split(rest, rest["diagnostic"], groups=rest["patient_id"]))

    df["split"] = "train"
    df.loc[df.index[test_idx], "split"] = "test"
    df.loc[rest.index[val_idx], "split"] = "val"

    patients = {s: set(df.loc[df["split"] == s, "patient_id"]) for s in ["train", "val", "test"]}
    assert not patients["train"] & patients["val"]
    assert not patients["train"] & patients["test"]
    assert not patients["val"] & patients["test"]

    return df[["img_id", "patient_id", "lesion_id", "diagnostic", "split"]]


if __name__ == "__main__":
    df = pd.read_csv("data/metadata.csv")
    df, removed = remove_duplicates(df, "data/images")
    removed[["img_id", "patient_id", "lesion_id", "diagnostic", "reason"]].to_csv(
        "results/removed_duplicates.csv", index=False)
    print(f"Usunięte obrazy: {len(removed)}")
    print(removed["reason"].value_counts())

    splits = make_split(df)
    splits.to_csv("results/splits.csv", index=False)
    print(splits["split"].value_counts())
    print(pd.crosstab(splits["diagnostic"], splits["split"], margins=True))
