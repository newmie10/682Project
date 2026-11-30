"""Matched title and thumbnail regressors for per-video log view counts."""

from copy import deepcopy

import numpy as np
import torch
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize
from torch import nn

SEED = 682


FEATURE_DIM = 96


HIDDEN_DIM = 128


DROPOUT = 0.25


MAX_EPOCHS = 50


PATIENCE = 8


BATCH_SIZE = 128


LEARNING_RATE = 0.002


WEIGHT_DECAY = 0.01


def fit_title_transform(rows):
    title = make_pipeline(
        FeatureUnion(
            [
                (
                    "words",
                    TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=10_000),
                ),
                (
                    "characters",
                    TfidfVectorizer(
                        analyzer="char",
                        ngram_range=(2, 4),
                        min_df=2,
                        max_features=10_000,
                    ),
                ),
            ]
        ),
        TruncatedSVD(n_components=FEATURE_DIM, random_state=SEED),
        StandardScaler(),
    )
    return title.fit([row["title"] for row in rows])


def make_regressor(n_inputs, initial_median):
    model = nn.Sequential(
        nn.Linear(n_inputs, HIDDEN_DIM),
        nn.GELU(),
        nn.Dropout(DROPOUT),
        nn.Linear(HIDDEN_DIM, 1),
    )
    with torch.no_grad():
        model[-1].bias.fill_(initial_median)
    return model


def train_head(
    train_x,
    val_x,
    train_targets,
    val_targets,
    device,
    seed=SEED,
    *,
    batch_size=BATCH_SIZE,
    max_epochs=MAX_EPOCHS,
):
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    train_x = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    train_y = torch.as_tensor(train_targets, dtype=torch.float32, device=device)
    if val_x is not None:
        val_x = torch.as_tensor(val_x, dtype=torch.float32, device=device)
        val_y = torch.as_tensor(val_targets, dtype=torch.float32, device=device)
    model = make_regressor(train_x.shape[1], float(np.median(train_targets))).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    loss = nn.L1Loss()
    best_error = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in torch.randperm(len(train_y), generator=shuffle).split(batch_size):
            batch = batch.to(device)
            optimizer.zero_grad()
            loss(model(train_x[batch]).squeeze(-1), train_y[batch]).backward()
            optimizer.step()
        if val_x is None:
            continue
        model.eval()
        with torch.inference_mode():
            error = float(loss(model(val_x).squeeze(-1).clamp_min(0), val_y))
        if not np.isfinite(error):
            raise ValueError("Nonfinite validation loss")
        history.append(error)
        if error < best_error:
            best_epoch, best_error = epoch, error
            best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break

    if val_x is None:
        best_epoch = max_epochs
        best_state = model.state_dict()
        forecasts = None
    else:
        model.load_state_dict(best_state)
        forecasts = np.expm1(predict_log(model, val_x, device))
    saved = {
        "input_dim": train_x.shape[1],
        "best_epoch": best_epoch,
        "validation_history": history,
        "state_dict": {name: tensor.cpu() for name, tensor in best_state.items()},
    }
    return forecasts, saved


def load_head(checkpoint, device):
    head = make_regressor(checkpoint["input_dim"], 0).to(device)
    head.load_state_dict(checkpoint["state_dict"])
    return head.eval()


@torch.no_grad()
def predict_log(head, features, device):
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    return head(x).squeeze(-1).clamp_min(0).cpu().numpy().astype(np.float64)


def feature_matrices(rows, train, title_embeddings, image_embeddings):
    def standardize(x):
        return StandardScaler().fit(x[train]).transform(x)

    def compress(x):
        x = normalize(x)
        transform = make_pipeline(
            PCA(n_components=FEATURE_DIM, svd_solver="randomized", random_state=SEED),
            StandardScaler(),
        )
        return transform.fit(x[train]).transform(x)

    titles = [r["title"] for r in rows]
    categories = np.array([[r["category"]] for r in rows])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
        categories[train]
    )
    text = fit_title_transform([rows[i] for i in train]).transform(titles)
    subscribers = standardize(np.array([[float(r["user_subscribers"])] for r in rows]))
    title_length = standardize(np.log1p([[len(t.split())] for t in titles]))
    baseline = np.column_stack(
        (
            subscribers,
            encoder.transform(categories),
            text,
            title_length,
            compress(title_embeddings),
        )
    )
    return {
        "clip_title_baseline": baseline,
        "clip_image": np.column_stack((baseline, compress(image_embeddings))),
    }
