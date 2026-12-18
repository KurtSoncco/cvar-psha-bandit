"""H-JEPA evaluation on the held-out TEST period (train 2006-2018, score 2019-2024) (audit E2b, C1-C3):
(a) H-JEPA, (c) the same head with the latent removed (ETAS kernel alone), (d) fitted ETASLite. Loss form:
old form total = L_forecast + w * L_JEPA (F2_W) or the normalised form
    total = (1 - lam) * L_forecast + lam * L_JEPA + (moment, VICReg, SIGReg as in the repo).
Usage (from the repo root): python audit/experiments/hjepa_eval.py cache | run <seed> <epochs> | etas
Env: F2_W=<w> or F2_LAM=<lam>; F2_H=<horizon days>; F2_CAT=<catalogue csv>; F2_TAG=<name>; F2_THREADS=<torch threads>;
F2_ETAS_MODE=complete|cascade_only|legacy (ETASLite variant for `etas`; default complete, see baselines.py);
MKL_THREADING_LAYER=SEQUENTIAL. Results go to audit/experiments/results/rerun_<TAG>.jsonl.
Review 2026-12-18 (audit/H9_REVIEW.md): the cache key includes the catalogue's checksum, the cache stores it and
every run checks it; each result row records its settings ("settings").
"""
import sys, os, json, time, math, hashlib, subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path
WT = str(Path(__file__).resolve().parents[2])  # repository root
sys.path.insert(0, WT + "/src")
import numpy as np, pandas as pd
from scipy.special import gammaln
import torch, yaml
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch import nn
from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import RegionGrid
from cvar_psha.eq_jepa.model_hjepa import (AnisotropicPPConfig, MultiScaleCatalogDataset, TwoScaleHJEPA,
                                           TwoScaleHJEPAConfig, latent_collapse_diagnostics)
from cvar_psha.eq_jepa.baselines import HistoricalRateBaseline, ETASLiteBaseline
sys.path.insert(0, WT + "/scripts")
torch.set_num_threads(int(os.environ.get("F2_THREADS", 4)))
DEV = torch.device(os.environ.get("F2_DEVICE", "cpu"))
HERE = os.path.dirname(os.path.abspath(__file__))
CAT = os.environ.get("F2_CAT", WT + "/experiments/iter3/california_m2_catalog.csv")
TAG = os.environ.get("F2_TAG", "real")
BOX = dict(min_lat=32.0, max_lat=42.0, min_lon=-125.0, max_lon=-114.0)
MAG_EDGES = (2.8, 3.5, 4.5, 5.5, 8.5)
P1 = yaml.safe_load(open(WT + "/experiments/agentic_psha/config.yaml"))["phase1_l0"]
G = RegionGrid(**BOX, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)


def load_events(min_mag=2.8):
    df = pd.read_csv(CAT)
    df = df[df.mag >= min_mag].copy()
    df["time"] = pd.to_datetime(df["time"], format="mixed", utc=True)
    df = df.sort_values("time")
    return [EarthquakeEvent(t.to_pydatetime(), float(a), float(b), max(float(d), 0.0), float(m), str(i))
            for t, a, b, d, m, i in zip(df.time, df.lat, df.lon, df.depth, df.mag, df.id)]


def pois_ll(n, mu):
    mu = np.clip(mu, 1e-12, None)
    return n * np.log(mu) - mu - gammaln(n + 1.0)


def rolling(y0, y1, stride):
    t = datetime(y0, 1, 1, tzinfo=timezone.utc); end = datetime(y1, 11, 20, tzinfo=timezone.utc); out = []
    while t <= end:
        out.append(t); t = t + timedelta(days=stride)
    return out


TRAIN_START_YR = int(os.environ.get("F2_START_YEAR", P1["train_start_year"]))
TRAIN_STRIDE = float(os.environ.get("F2_STRIDE", P1["train_stride_days"]))
TEST_STRIDE = float(os.environ.get("F2_TEST_STRIDE", P1["test_stride_days"]))
TRAIN = rolling(TRAIN_START_YR, P1["train_end_year"], TRAIN_STRIDE)   # full training years (default 2006-2018)
TEST = rolling(P1["test_start_year"], P1["test_end_year"], TEST_STRIDE)     # held-out test 2019-2024 (look #2)
H = float(os.environ.get("F2_H", P1["horizon_days"]))


def _sha1(path, n=12):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


CAT_SHA = _sha1(CAT)
CACHE = f"/.cache/{TAG}_{CAT_SHA}_y{TRAIN_START_YR}_s{TRAIN_STRIDE:g}_ts{TEST_STRIDE:g}_H{H:g}.pt"


def settings():
    """Everything that defines a run, stored with its result row."""
    try:
        commit = subprocess.run(["git", "-C", WT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    return dict(catalogue_file=os.path.basename(CAT), catalogue_sha1=CAT_SHA, train_start=str(TRAIN[0].date()),
                train_stride_days=TRAIN_STRIDE, test_stride_days=TEST_STRIDE, n_test_windows=len(TEST), H=H,
                tectonic_floor=os.environ.get("F2_TECTONIC_FLOOR", "1") != "0", F2_W=W_ENV, F2_LAM=LAM_ENV,
                threads=torch.get_num_threads(), device=str(DEV), git_commit=commit)


def load_cache():
    C = torch.load(HERE + CACHE, weights_only=False)
    if C.get("catalogue_sha1") != CAT_SHA:
        raise RuntimeError(f"cache {CACHE} was built from another catalogue ({C.get('catalogue_sha1')} != {CAT_SHA})")
    return C
os.makedirs(HERE + "/.cache", exist_ok=True)


def obs_counts(ev, times):
    out = np.zeros((len(times), G.n_cells, G.n_mag))
    tt = np.array([e.time.timestamp() for e in ev])
    for w, t in enumerate(times):
        a, b = np.searchsorted(tt, t.timestamp()), np.searchsorted(tt, (t + timedelta(days=H)).timestamp())
        for e in ev[a:b]:
            if e.depth_km > 60.0: continue
            c, m = G.cell_index(e), G.mag_index(e.magnitude)
            if c is not None and m is not None: out[w, c, m] += 1
    return out


def build_cache():
    ev = load_events()
    ds = MultiScaleCatalogDataset(ev, TRAIN + TEST, horizons_days=H, max_events=256)
    items = [ds[i] for i in range(len(ds))]
    base = HistoricalRateBaseline(G, 0.1).fit_predict([e for e in ev if TRAIN[0] <= e.time < TEST[0] and e.depth_km <= 60],
                                                      H, issue_time=TEST[0], history_start=TRAIN[0])
    torch.save({"items": items, "obs_test": obs_counts(ev, TEST), "base": base, "catalogue_sha1": CAT_SHA}, HERE + CACHE)
    print("cache", len(items), flush=True)


def binned_scores(rates, obs, base):
    N = obs.sum()
    ll = pois_ll(obs, rates).sum(); llb = pois_ll(obs, base[None]).sum()
    ll_w = pois_ll(obs, rates).sum((1, 2)); llb_w = pois_ll(obs, base[None]).sum((1, 2)); n_w = obs.sum((1, 2))
    return dict(ll_w=ll_w.tolist(), llb_w=llb_w.tolist(), n_w=n_w.tolist(),
                ll_per_window=float(ll / len(obs)), ig_per_event=float((ll - llb) / N), n_events=float(N),
                mean_pred=float(rates.sum((1, 2)).mean()), mean_obs=float(obs.sum((1, 2)).mean()),
                corr_counts=float(np.corrcoef(rates.sum((1, 2)), obs.sum((1, 2)))[0, 1]))


def make_model(seed, items, tr_idx):
    from run_agentic_hjepa_benchmark import _warmstart_anisotropic_components
    torch.manual_seed(seed); np.random.seed(seed)
    tf_add = os.environ.get("F2_TECTONIC_FLOOR", "1") != "0"
    pp = AnisotropicPPConfig(dim_slow=P1["dim_slow"], dim_fast=P1["dim_fast"], n_components=P1["n_components"],
                             bg_uniform_eps=0.14, tectonic_floor_additive=tf_add)
    m = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=P1["dim_slow"], dim_fast=P1["dim_fast"], pp=pp))
    _warmstart_anisotropic_components(m, items, tr_idx, seed=seed)
    return m


def pp_loss(model, par, batch):
    """Point-process part of TwoScaleHJEPA.loss (teacher-forced Hawkes LL + regime shrinkage + moment hinge)."""
    fut = batch["future_events"]; h = batch["horizon_days"]
    p_ev = batch.get("parent_events", batch["events"])
    p_mk = batch.get("parent_mask", batch["event_mask"])
    ll = model.pp_head.log_likelihood(par, lon=fut[..., 2], lat=fut[..., 1], dep=fut[..., 3], mag=fut[..., 4],
                                      mask=batch["future_mask"], horizon_days=h, future_count=batch.get("future_count"),
                                      ht_scale=batch.get("ht_scale"), fut_dt=fut[..., 0], past_events=p_ev,
                                      past_mask=p_mk, teacher_forced_hawkes=True)
    reg_pen = model.pp_head.regime_modulation_penalty(par)
    sec = model.pp_head.secular_moment_rate_nm_yr(par).mean()
    lr_ = torch.log(sec.clamp_min(1e12) / model.cfg.pp.target_moment_rate_nm_yr)
    mom = F.relu(math.log(0.5) - lr_).pow(2) + F.relu(lr_ - math.log(1.6)).pow(2)
    return -ll.mean() / 12.0 + reg_pen + model.cfg.moment_budget_weight * mom


def _to_dev(batch):
    return {k: (v.to(DEV, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def evaluate(model, loader, z_override=None):
    mag_edges = torch.tensor(MAG_EDGES, device=DEV)
    rates, cont_ll, zf = [], 0.0, []
    model.eval()
    with torch.no_grad():
        for raw_b in loader:
            batch = _to_dev(raw_b)
            B = batch["events"].shape[0]
            if z_override is None:
                zs, zfa = model.encode(batch["events"], batch["event_mask"], batch["long_history"],
                                       batch.get("excitation"), regime_context=batch.get("regime_context"))
            else:
                zs, zfa = z_override[0].expand(B, -1), z_override[1].expand(B, -1)
            p_ev = batch.get("parent_events", batch["events"])
            p_mk = batch.get("parent_mask", batch["event_mask"])
            par = model.pp_head(zs, zfa, batch["horizon_days"], events=p_ev, event_mask=p_mk)
            fut = batch["future_events"]
            cont_ll += float(model.pp_head.log_likelihood(par, fut[..., 2], fut[..., 1], fut[..., 3], fut[..., 4], batch["future_mask"],
                                                          batch["horizon_days"], future_count=batch["future_count"],
                                                          ht_scale=batch.get("ht_scale")).sum().detach().cpu())
            rates.append(model.pp_head.grid_rates(par, mag_edges).detach().cpu().double().numpy()); zf.append(zfa.detach().cpu().numpy())
    return np.concatenate(rates), cont_ll, np.concatenate(zf)


W_ENV, LAM_ENV = os.environ.get("F2_W"), os.environ.get("F2_LAM")


def set_weights(model):
    if LAM_ENV is not None:
        lam = float(LAM_ENV); model._fc_w, model._jepa_w = 1.0 - lam, lam
        return {"form": "lambda", "lam": lam, "fc_w": 1.0 - lam, "jepa_w": lam}
    w = float(W_ENV if W_ENV is not None else model.cfg.jepa_loss_weight); model._fc_w, model._jepa_w = 1.0, w
    return {"form": "w", "w": w, "fc_w": 1.0, "jepa_w": w}


def run(seed, epochs):
    C = load_cache()
    items = C["items"]; n_tr = len(TRAIN)
    tr_idx = list(range(n_tr)); te_items = items[n_tr:]
    te_loader = DataLoader(te_items, batch_size=64, shuffle=False)
    tr_eval = DataLoader(items[:n_tr], batch_size=64, shuffle=False)
    n_te_events = float(sum(float(it["future_count"]) for it in te_items))
    out = dict(seed=seed, epochs=epochs, n_train=n_tr, n_test=len(te_items), split="test_2019_2024", catalogue=TAG, H=H,
               settings=settings())
    model = make_model(seed, items, tr_idx).to(DEV)
    out["weights"] = set_weights(model)
    two_stage = LAM_ENV is not None and float(LAM_ENV) >= 1.0
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(items[:n_tr], batch_size=int(P1["batch_size"]), shuffle=True, generator=gen)
    opt = torch.optim.AdamW([p for n, p in model.named_parameters() if "disp_r" not in n and p.requires_grad],
                            lr=float(P1["lr"]), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-4)
    total = epochs * len(loader); step = 0; t0 = time.time()
    for ep in range(epochs):  # lam = 1: stage 1, encoder trained on L_JEPA (+ regularisers) only
        model.train()
        for raw_b in loader:
            batch = _to_dev(raw_b)
            loss, _ = model.loss(batch)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
            step += 1; model.update_target_ema(step, total)
        sched.step()
        print(f"  (a) epoch {ep+1} {time.time()-t0:.0f}s", flush=True)
    if two_stage:  # stage 2: encoder frozen, head trained on the forecast likelihood (+ moment hinge)
        head = [p for n, p in model.pp_head.named_parameters() if "disp_r" not in n]
        opt = torch.optim.AdamW(head, lr=float(P1["lr"]), weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-4)
        gen2 = torch.Generator().manual_seed(seed + 1000)
        loader2 = DataLoader(items[:n_tr], batch_size=int(P1["batch_size"]), shuffle=True, generator=gen2)
        for ep in range(epochs):
            model.train()
            for raw_b in loader2:
                batch = _to_dev(raw_b)
                with torch.no_grad():
                    zs, zf = model.encode(batch["events"], batch["event_mask"], batch["long_history"],
                                          batch.get("excitation"), regime_context=batch.get("regime_context"))
                p_ev = batch.get("parent_events", batch["events"])
                p_mk = batch.get("parent_mask", batch["event_mask"])
                par = model.pp_head(zs, zf, batch["horizon_days"], events=p_ev, event_mask=p_mk, skip_volterra_psi=True)
                loss = pp_loss(model, par, batch)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head, 2.0); opt.step()
            sched.step()
            print(f"  (stage 2) epoch {ep+1} {time.time()-t0:.0f}s", flush=True)
    out["train_min_a"] = (time.time() - t0) / 60
    ra, cla, zte = evaluate(model, te_loader)
    out["a"] = binned_scores(ra, C["obs_test"], C["base"]); out["a"]["cont_ll_per_event"] = cla / n_te_events
    out["a"]["latent"] = latent_collapse_diagnostics(zte)

    # ---- (c) ETAS kernel alone: constant learnable latents, same head, same warm start and loss (as in the F2 runner)
    mc = make_model(seed, items, tr_idx).to(DEV)
    zs_c = nn.Parameter(torch.zeros(1, P1["dim_slow"], device=DEV)); zf_c = nn.Parameter(torch.zeros(1, P1["dim_fast"], device=DEV))
    params = [p for n, p in mc.pp_head.named_parameters() if "disp_r" not in n] + [zs_c, zf_c]
    opt = torch.optim.AdamW(params, lr=float(P1["lr"]), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-4)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(items[:n_tr], batch_size=int(P1["batch_size"]), shuffle=True, generator=gen)
    t0 = time.time()
    for ep in range(epochs):
        mc.train()
        for raw_b in loader:
            batch = _to_dev(raw_b)
            B = batch["events"].shape[0]
            p_ev = batch.get("parent_events", batch["events"])
            p_mk = batch.get("parent_mask", batch["event_mask"])
            par = mc.pp_head(zs_c.expand(B, -1), zf_c.expand(B, -1), batch["horizon_days"], events=p_ev, event_mask=p_mk, skip_volterra_psi=True)
            loss = pp_loss(mc, par, batch)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 2.0); opt.step()
        sched.step()
    out["train_min_c"] = (time.time() - t0) / 60
    rc, clc, _ = evaluate(mc, te_loader, (zs_c.detach(), zf_c.detach()))
    out["c"] = binned_scores(rc, C["obs_test"], C["base"])
    print(json.dumps(out), flush=True)
    with open(HERE + f"/results/rerun_{TAG}.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")


def etas():
    """Fitted ETASLite (ML on the training years), scored like the models (as in the F2 runner)."""
    C = load_cache()
    ev = [e for e in load_events() if e.depth_km <= 60]
    mode = os.environ.get("F2_ETAS_MODE", "complete")
    et = ETASLiteBaseline(G, in_window_cascade=mode in ("complete", "cascade_only"), decluster_background=mode == "complete")
    info = et.fit(ev, TRAIN[0], TEST[0])
    rates = np.stack([et.fit_predict([e for e in ev if e.time < t], H, issue_time=t) for t in TEST])
    res = dict(d=binned_scores(rates, C["obs_test"], C["base"]), fit={k: v for k, v in info.items() if not hasattr(v, "__len__")},
               catalogue=TAG, H=H, etas_mode=mode, settings=settings())
    print(json.dumps(res), flush=True)
    with open(HERE + f"/results/rerun_{TAG}.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "cache": build_cache()
    elif sys.argv[1] == "etas": etas()
    else: run(int(sys.argv[2]), int(sys.argv[3]))
