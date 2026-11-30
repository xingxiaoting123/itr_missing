# =====================================================================
# impute_nn.py -- neural-network imputers called from R through reticulate.
#
#   impute_with_remasker()     masked-autoencoding transformer (ReMasker style)
#   impute_with_autoencoder()  plain autoencoder (not used in the paper)
#
# Corrected 30 Nov 2026. In the earlier version (git tag
# "simulations-as-first-run") the re-masked entries entered the loss but were
# NOT hidden from the model input, and truly missing entries (input 0 = column
# mean after standardisation) were trained towards a target of 0. The network
# therefore returned, in practice, the column mean: the method labelled
# ReMasker behaved like mean imputation. Here
#   * masked entries (missing + re-masked) are replaced in the INPUT by a
#     learnable mask token, so they must be predicted from the other variables;
#   * the loss uses re-masked entries only (their true value is known);
#   * a new random re-mask is drawn for every batch;
#   * there is a seed argument, and the device defaults to the CPU.
# =====================================================================
import typing as T
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


def _select_numeric(df: pd.DataFrame) -> T.Tuple[pd.DataFrame, pd.Index]:
    num_cols = df.select_dtypes(include=[np.number]).columns
    return df[num_cols].copy(), num_cols


def _standardize(df_num: pd.DataFrame):
    arr = df_num.to_numpy(dtype=np.float64)
    means = np.nanmean(arr, axis=0)
    stds = np.nanstd(arr, axis=0, ddof=1)
    stds[~np.isfinite(stds) | (stds == 0)] = 1.0
    with np.errstate(invalid="ignore"):          # NaN (missing) cells stay NaN
        std_arr = ((arr - means) / stds).astype(np.float32)
    return std_arr, means, stds


class RemaskerTransformer(nn.Module):
    def __init__(self, d_in: int, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2, dim_feedforward: int = 128, dropout: float = 0.1):
        super().__init__()
        self.value_embed = nn.Linear(1, d_model)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, d_in, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                           dim_feedforward=dim_feedforward,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        # x: (B, D) values (anything at masked positions); masked: (B, D) bool
        h = self.value_embed(x.unsqueeze(-1))
        h = torch.where(masked.unsqueeze(-1), self.mask_token.expand_as(h), h)
        h = self.encoder(h + self.pos_embed)
        return self.head(h).squeeze(-1)


def impute_with_remasker(df: pd.DataFrame, epochs: int = 300, batch_size: int = 32,
                         lr: float = 1e-3, mask_prob: float = 0.3,
                         d_model: int = 64, nhead: int = 4, num_layers: int = 2,
                         dim_feedforward: int = 128, weight_decay: float = 1e-2,
                         seed: T.Optional[int] = None, device: str = "cpu") -> pd.DataFrame:
    if seed is not None:
        torch.manual_seed(int(seed))
    df = df.copy()
    df_num, num_cols = _select_numeric(df)
    if len(num_cols) == 0 or not df_num.isna().to_numpy().any():
        return df

    X_std, means, stds = _standardize(df_num)
    obs = ~np.isnan(X_std)
    X = torch.tensor(np.nan_to_num(X_std, nan=0.0), dtype=torch.float32, device=device)
    O = torch.tensor(obs, dtype=torch.bool, device=device)
    n = X.shape[0]

    model = RemaskerTransformer(X.shape[1], d_model, nhead, num_layers, dim_feedforward).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(int(epochs)):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, int(batch_size)):
            idx = perm[start:start + int(batch_size)]
            xb, ob = X[idx], O[idx]
            remask = (torch.rand(xb.shape, device=device) < mask_prob) & ob   # hide some observed
            if not remask.any():
                continue
            pred = model(xb, remask | ~ob)                                    # hidden from input
            loss = ((pred - xb) ** 2)[remask].mean()                          # known targets only
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(X, ~O).cpu().numpy()
    X_out = X_std.copy()
    X_out[~obs] = pred[~obs]
    df[num_cols] = X_out.astype(np.float64) * stds + means
    return df


# ---------------------------------------------------------------------
# Plain autoencoder (kept from the earlier file; not used in the paper)
# ---------------------------------------------------------------------
class TabularMaskDataset(Dataset):
    def __init__(self, X: np.ndarray, mask_prob: float = 0.15, for_remasker: bool = True):
        self.X = X.astype(np.float32)
        self.obs_mask = (~np.isnan(self.X)).astype(np.float32)
        self.mask_prob = mask_prob
        self.for_remasker = for_remasker
        self.X_in = np.nan_to_num(self.X, nan=0.0)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = self.X_in[idx]
        obs = self.obs_mask[idx]
        if self.for_remasker:
            addl_mask = (np.random.rand(*obs.shape) < self.mask_prob).astype(np.float32) * obs
        else:
            addl_mask = np.zeros_like(obs, dtype=np.float32)
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(obs, dtype=torch.float32),
            torch.tensor(addl_mask, dtype=torch.float32),
        )


class Autoencoder(nn.Module):
    def __init__(self, d_in: int, hidden: T.Tuple[int, ...] = (128, 64, 32)):
        super().__init__()
        layers = []
        prev = d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec_layers = []
        prev = hidden[-1]
        for h in reversed(hidden[:-1]):
            dec_layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec_layers += [nn.Linear(prev, d_in)]
        self.encoder = nn.Sequential(*layers)
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out

def _masked_mse(pred, target, mask):
    denom = torch.clamp(mask.sum(), min=1.0)
    return ((pred - target) ** 2 * mask).sum() / denom

def _train_autoencoder(X: np.ndarray, epochs=200, batch_size=64, lr=1e-3, device="cpu"):
    model = Autoencoder(d_in=X.shape[1]).to(device)
    ds = TabularMaskDataset(X, mask_prob=0.0, for_remasker=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for xb, obs, _ in dl:
            xb, obs = xb.to(device), obs.to(device)
            pred = model(xb)
            loss = _masked_mse(pred, xb, obs)
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def impute_with_autoencoder(df: pd.DataFrame, epochs=200, batch_size=64, lr=1e-3, device: str = "cpu"):
    df = df.copy()
    df_num, num_cols = _select_numeric(df)
    if len(num_cols) == 0 or not df_num.isna().to_numpy().any():
        return df
    X_std, means, stds = _standardize(df_num)
    model = _train_autoencoder(X_std, int(epochs), int(batch_size), lr, device)
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(np.nan_to_num(X_std, nan=0.0), dtype=torch.float32, device=device)).cpu().numpy()
    obs = ~np.isnan(X_std)
    X_out = X_std.copy(); X_out[~obs] = pred[~obs]
    df[num_cols] = X_out.astype(np.float64) * stds + means
    return df
