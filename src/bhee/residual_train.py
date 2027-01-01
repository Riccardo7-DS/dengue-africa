"""Phase C, neural side: corrections to the rolling base forecasts of bhee.residual (torch, CPU).

Arms: what x the correction b + f(x) sees at the issue date
    none        nothing: only the level b and the dispersion shift d
    season      two seasonal harmonics of the target week
    scrambled   raw of another district and time (noise.npz)
    raw         8 components of the 9 weeks of raw ERA5 (attc_daily)
    v15, v15_random    8 components of the map-fixed district V15 (Brazil labels to 2018) and of one untrained copy
    ssl, ssl_random    8 components of a small attention encoder trained to fill in masked weeks of ERA5, and untrained
    resid       the same encoder trained from scratch on the residual task itself, through an 8-unit bottleneck
f: 8 -> 16 -> 1, tanh, last layer starts at 0, weight decay. Loss: negative log of the mean NB2 likelihood over the M
draws of the base forecast (zero-truncated on positive-only rows). Every batch draws countries with equal probability.
For target T, period p: rows of all countries but T with weeks known at the first issue date. Three seeds; each holds out
three other source countries, and training stops at the step with the best held-out loss, step 0 (no correction) included.
The three corrections are averaged.

Usage  PYTHONPATH=src ~/venvs/dengue-torch/bin/python -m bhee.residual_train encoder
       PYTHONPATH=src ~/venvs/dengue-torch/bin/python -m bhee.residual_train corrections --horizon 1
Output outputs/bhee/cache_v2/{ssl,ssl_random}.npz, outputs/bhee/redo/residual/{windows.npy, corrections_h<h>_<arm>.parquet, training_h<h>_<arm>.csv}
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn

from bhee.attention import CACHE, RAW, T, raw_windows, reduce
from bhee import redo

OUT = redo.OUT / "residual"
M, SEEDS = 16, 3
PERIODS = {"V": ("2019-01-01", "2020-02-29"), "A": ("2020-03-01", "2021-12-31")}
FILES = {"scrambled": "noise", "raw": "attc_daily", "v15": "fatt_trained", "v15_random": "fatt_random0", "ssl": "ssl", "ssl_random": "ssl_random"}
TARGETS = ("ARGENTINA", "BOLIVIA", "COLOMBIA", "MEXICO", "NICARAGUA", "PANAMA", "PARAGUAY", "PERU", "VENEZUELA")


class Encoder(nn.Module):
    """[n, 9, 6] -> [n, 8]."""

    def __init__(self, dim: int = 32, out: int = 8):
        super().__init__()
        self.inp, self.mask = nn.Linear(len(RAW), dim), nn.Parameter(torch.zeros(dim))
        self.pos = nn.Parameter(torch.randn(T, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, 4, 64, 0.0, batch_first=True, norm_first=True)
        self.body, self.out = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False), nn.Linear(dim, out)

    def forward(self, x, hidden=None):
        e = self.inp(x)
        if hidden is not None:
            e = torch.where(hidden[..., None], self.mask, e)
        return self.out(self.body(e + self.pos).mean(1))


class Correction(nn.Module):
    def __init__(self, n_in: int, encoder: bool = False):
        super().__init__()
        self.b, self.d = nn.Parameter(torch.zeros(())), nn.Parameter(torch.zeros(()))
        self.enc = Encoder() if encoder else None
        self.net = nn.Sequential(nn.Linear(n_in, 16), nn.Tanh(), nn.Linear(16, 1)) if n_in else None
        if n_in:
            nn.init.zeros_(self.net[-1].weight), nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        if self.net is None:
            return self.b.expand(len(x))
        return self.b + self.net(self.enc(x) if self.enc is not None else x)[:, 0]


def loss(f, d, y, trunc, m, la):
    """Mean over rows of -log mean_s NB2(y | exp(m_s + f), exp(la_s + d)). m, la: [n, M]."""
    la = (la + d).clamp(-8, 4)
    lm = m + f[:, None]
    r, l1, y = torch.exp(-la), torch.log1p(torch.exp(la + lm)), y[:, None]
    ll = torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1) - r * l1 + y * (la + lm - l1)
    ll = ll - trunc[:, None] * torch.log(-torch.expm1((-r * l1).clamp(max=-1e-7)))
    return -(torch.logsumexp(ll, 1) - np.log(m.shape[1]))


def windows(zones, weeks, country) -> np.ndarray:
    """[zones, weeks, 9, 6]: attc_daily's input before its PCA: centred by country, scaled on Brazil, 2013-2018."""
    fit = (weeks >= np.datetime64("2013-01-01")) & (weeks <= np.datetime64("2018-12-31"))
    x = raw_windows(zones, weeks)
    for c in np.unique(country):
        x[country == c] -= np.nanmean(x[country == c][:, fit], axis=(0, 1), dtype=np.float64).astype(np.float32)
    b = x[country == "BRAZIL"][:, fit].reshape(-1, x.shape[2])
    return np.clip(x / np.nanstd(b, 0, dtype=np.float64).astype(np.float32), -6, 6).reshape(*x.shape[:2], T, len(RAW))


def encoder(steps: int = 6000, batch: int = 1024) -> None:
    z = np.load(CACHE / "attc_daily.npz")
    zones, weeks = z["zone"], z["week"].astype("datetime64[D]")
    lab = pd.read_parquet(CACHE / "zones.parquet").set_index("zone")["country"].reindex(zones).to_numpy(str)
    x = windows(zones, weeks, lab)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "windows.npy", x.astype(np.float16))
    ok = np.isfinite(x).all((2, 3))
    fit = ok & ((weeks >= np.datetime64("2013-01-01")) & (weeks <= np.datetime64("2018-12-31")))[None]
    rng, cs = np.random.default_rng(0), np.unique(lab)
    pool = {c: np.argwhere(fit & (lab == c)[:, None]) for c in cs}
    torch.manual_seed(0)
    enc, dec = Encoder(), nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, T * len(RAW)))

    def write(name):
        out = np.full((*x.shape[:2], 8), np.nan, np.float32)
        with torch.inference_mode():
            i = np.argwhere(ok)
            for j in np.array_split(i, max(len(i) // 50000, 1)):
                out[j[:, 0], j[:, 1]] = enc(torch.from_numpy(x[j[:, 0], j[:, 1]])).numpy()
        np.savez(CACHE / f"{name}.npz", x=reduce(out, lab, weeks, False).astype(np.float32), zone=zones, week=weeks)
    write("ssl_random")
    opt = torch.optim.AdamW([*enc.parameters(), *dec.parameters()], 1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps)
    hist = []
    for s in range(steps):
        i = np.concatenate([pool[c][rng.integers(0, len(pool[c]), batch // len(cs) + 1)] for c in cs])
        t = torch.from_numpy(x[i[:, 0], i[:, 1]])
        hidden = torch.rand(len(t), T) < 0.4
        r = (dec(enc(t, hidden)).reshape(t.shape) - t) ** 2
        l = r[hidden].mean()
        opt.zero_grad(), l.backward(), opt.step(), sched.step()
        hist.append(l.item() / t[hidden].var().item())
        if s % 1000 == 999:
            print(f"step {s + 1}: {np.mean(hist[-300:]):.3f} of the variance of the hidden weeks unexplained", flush=True)
    write("ssl")
    torch.save(enc.state_dict(), OUT / "ssl_encoder.pt")


def train(x, n_in, enc, t: dict, country, held, seed, steps, batch=4096, lr=3e-3):
    """x: [n, ...] inputs; returns the model at its best held-out step and that step with its loss change."""
    torch.manual_seed(seed)
    rng, m = np.random.default_rng(seed), Correction(n_in, enc)
    tr = [np.flatnonzero(country == c) for c in np.unique(country) if c not in held]
    va = np.concatenate([rng.choice(i, min(len(i), 6000), replace=False) for i in (np.flatnonzero(country == c) for c in held)])
    vc = country[va]
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-2)

    def held_out():
        with torch.inference_mode():
            l = loss(m(x[va]), m.d, *(t[k][va] for k in ("y", "trunc", "m", "la"))).numpy()
        return float(np.mean([l[vc == c].mean() for c in held]))
    start = held_out()
    best, state, at = start, {k: v.clone() for k, v in m.state_dict().items()}, 0
    for s in range(1, steps + 1):
        i = np.concatenate([c[rng.integers(0, len(c), batch // len(tr))] for c in tr])
        l = loss(m(x[i]), m.d, *(t[k][i] for k in ("y", "trunc", "m", "la"))).mean()
        opt.zero_grad(), l.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if s % 25 == 0:
            v = held_out()
            if v < best:
                best, state, at = v, {k: v.clone() for k, v in m.state_dict().items()}, s
    m.load_state_dict(state)
    return m.eval(), {"step": at, "held_out_gain": start - best}


def corrections(h: int, arms: list[str], targets: list[str], steps: int = 600) -> None:
    from bhee.covariates import attention
    d = pd.read_parquet(OUT / f"base_h{h}.parquet")
    rows = pd.read_parquet(CACHE / f"rows_h{h}.parquet", columns=["zone", "week", "origin", "country", "s1", "c1", "s2", "c2"])
    rows = rows[(rows["week"] >= PERIODS["V"][0]) & (rows["week"] <= PERIODS["A"][1]) & rows["country"].isin(targets)].reset_index(drop=True)
    W = np.load(OUT / "windows.npy", mmap_mode="r") if "resid" in arms else None
    z = np.load(CACHE / "attc_daily.npz")
    zi, wi = pd.Index(z["zone"]), pd.DatetimeIndex(z["week"])

    def inputs(arm, r):
        if arm == "none":
            return np.zeros((len(r), 1), np.float32)
        if arm == "season":
            return r[["s1", "c1", "s2", "c2"]].to_numpy(np.float32)
        if arm == "resid":
            i, j = zi.get_indexer(r["zone"]), wi.get_indexer(r["origin"])
            o = np.where((i >= 0)[:, None, None], np.asarray(W[i, j], np.float32), np.nan)
            return np.nan_to_num(o)
        return attention(FILES[arm], r).astype(np.float32)
    t = {"y": torch.tensor(d["y"].to_numpy(np.float32)), "trunc": torch.tensor(d["truncated"].to_numpy(np.float32)),
         "m": torch.tensor(d[[f"m{i}" for i in range(M)]].to_numpy(np.float32)), "la": torch.tensor(d[[f"a{i}" for i in range(M)]].to_numpy(np.float32))}
    out, log = [], []
    for arm in arms:
        X, E = torch.from_numpy(inputs(arm, d)), torch.from_numpy(inputs(arm, rows))
        for p, (t0, t1) in PERIODS.items():
            known = (d["week"] <= pd.Timestamp(t0) - pd.Timedelta(weeks=h)).to_numpy()
            for c in targets:
                use = np.flatnonzero(known & (d["country"] != c).to_numpy())
                co = d["country"].to_numpy(str)[use]
                q = np.flatnonzero(((rows["country"] == c) & (rows["week"] >= t0) & (rows["week"] <= t1)).to_numpy())
                sub, f, dd = {k: v[use] for k, v in t.items()}, [], []
                for s in range(SEEDS):
                    held = list(np.random.default_rng([s, len(c)]).choice(np.unique(co), 3, replace=False))
                    m, i = train(X[use], 0 if arm == "none" else 8 if arm == "resid" else X.shape[1], arm == "resid", sub, co, held, s, steps)
                    with torch.inference_mode():
                        f.append(np.concatenate([m(E[k]).numpy() for k in np.array_split(q, max(len(q) // 20000, 1))]))
                    dd.append(m.d.item())
                    log.append({"arm": arm, "period": p, "country": c, "seed": s, "d": dd[-1], "sd_f": f[-1].std(), "mean_f": f[-1].mean(), **i})
                out.append(rows.loc[q, ["zone", "week", "country"]].assign(arm=arm, period=p, f=np.mean(f, 0), d=np.mean(dd)))
        name = f"h{h}_{arm}" + ("" if len(targets) == len(TARGETS) else "_try")
        pd.concat(out, ignore_index=True).to_parquet(OUT / f"corrections_{name}.parquet", index=False)
        pd.DataFrame(log).to_csv(OUT / f"training_{name}.csv", index=False)
        print(h, arm, pd.DataFrame(log).query("arm == @arm")[["step", "held_out_gain", "sd_f"]].mean().round(4).to_dict(), flush=True)
        out, log = [], []


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("encoder", "corrections"))
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--arms", nargs="+", default=["none", "season", *FILES, "resid"])
    ap.add_argument("--targets", nargs="+", default=list(TARGETS))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    encoder() if a.step == "encoder" else corrections(a.horizon, a.arms, a.targets)
