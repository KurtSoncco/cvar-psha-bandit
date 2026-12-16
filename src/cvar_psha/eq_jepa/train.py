"""CLI training entry point: trains EQ-JEPA and writes CSEP-style rates.

Trains with a horizon-conditioned negative-binomial head (see model.py): the same
issue-time windows are replayed at several ``horizons`` (days) via a ConcatDataset so
the model actually sees varying horizon_days during training and learns a real
horizon response, rather than the single constant it would otherwise memorize.

Audit F23: the split is by time. Training uses ``training.issue_times`` whose target windows
end before the first ``testing.issue_times`` entry; forecasts are written for the held-out
test issue times only (one file per issue time and horizon, never averaged across issue
times); torch, numpy and the DataLoader shuffling are seeded (``training.seed``/``seed``).
"""
from __future__ import annotations
import argparse, json, random, warnings
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader
import yaml
from cvar_psha.eq_jepa.catalog import CatalogQuery, get_catalog_client
from cvar_psha.eq_jepa.data import CatalogWindowDataset, RegionGrid
from cvar_psha.eq_jepa.model import EQJEPA, EQJEPAConfig, negative_binomial_nll

def load_events(cfg):
    source=cfg["catalog"]["source"]; client=get_catalog_client(source)
    if source.lower() in {"kiknet","k-net","knet","local","cached"}: return client.fetch_csv(cfg["catalog"]["csv"])
    q=CatalogQuery(**{**cfg["catalog"]["query"], "start_time": datetime.fromisoformat(cfg["catalog"]["query"]["start_time"]).replace(tzinfo=timezone.utc), "end_time": datetime.fromisoformat(cfg["catalog"]["query"]["end_time"]).replace(tzinfo=timezone.utc)})
    return client.fetch(q)

def build_multi_horizon_dataset(events, g, times, windows, horizons):
    datasets=[]
    for h in horizons:
        w=dict(windows); w["horizon_days"]=h
        datasets.append(CatalogWindowDataset(events,g,times,**w))
    return ConcatDataset(datasets)

def _utc(t):
    t = datetime.fromisoformat(t) if isinstance(t, str) else t
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t

def time_split(cfg, horizons):
    """(train_times, test_times): chronological split by the config periods (audit F23).

    Training issue times whose longest target window [t, t + max(horizons)) reaches the first
    test issue time are dropped, so no test-period event enters a training target. Without a
    ``testing`` section the last 20% of the issue times are held out.
    """
    train = sorted(_utc(t) for t in cfg["training"]["issue_times"])
    if cfg.get("testing", {}).get("issue_times"):
        test = sorted(_utc(t) for t in cfg["testing"]["issue_times"])
    else:
        warnings.warn("no testing.issue_times in config: holding out the last 20% of issue times", stacklevel=2)
        n_test = max(1, int(round(0.2 * len(train))))
        train, test = train[:-n_test], train[-n_test:]
    cut = test[0]
    h_max = timedelta(days=float(max(horizons)))
    kept = [t for t in train if t + h_max <= cut]
    if len(kept) < len(train):
        warnings.warn(f"dropped {len(train) - len(kept)} training issue times whose target window overlaps the test period", stacklevel=2)
    if not kept:
        raise ValueError("no training issue time ends before the test period")
    return kept, test

def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)

def main(argv=None):
    p=argparse.ArgumentParser(description="Train EQ-JEPA from an earthquake catalogue")
    p.add_argument("--config", required=True); args=p.parse_args(argv)
    cfg=yaml.safe_load(Path(args.config).read_text())
    seed=int(cfg["training"].get("seed", cfg.get("seed", 0))); gen=seed_everything(seed)
    events=load_events(cfg)
    g=RegionGrid(**cfg["grid"])
    windows=cfg["training"].get("windows",{}); horizons=cfg["training"].get("horizons",[windows.get("horizon_days",1)])
    train_times, test_times = time_split(cfg, horizons)
    ds=build_multi_horizon_dataset(events,g,train_times,windows,horizons)
    dl=DataLoader(ds,batch_size=cfg["training"].get("batch_size",8),shuffle=True,generator=gen)
    model=EQJEPA(EQJEPAConfig(g.n_cells,g.n_mag,dim=cfg["model"].get("dim",128))); opt=torch.optim.AdamW(model.parameters(),lr=cfg["training"].get("lr",3e-4))
    epochs=cfg["training"].get("epochs",10); total_steps=epochs*len(dl); step=0
    for epoch in range(epochs):
        model.train()
        for batch in dl:
            loss, metrics=model.loss(batch,batch); opt.zero_grad(); loss.backward(); opt.step()
            step+=1; model.update_target(step, total_steps)
        print(f"epoch={epoch+1} {metrics}")
    out=Path(cfg.get("output_dir","results/eq_jepa")); out.mkdir(parents=True,exist_ok=True); torch.save({"state_dict":model.state_dict(),"config":asdict(model.cfg)},out/"model.pt")
    test_w = dict(windows)
    test_ds = {h: CatalogWindowDataset(events, g, test_times, **{**test_w, "horizon_days": h}) for h in horizons}
    scores = {}
    model.eval()
    with torch.no_grad():
        for h, dsh in test_ds.items():
            nll = [float(negative_binomial_nll(b["counts"], *model.forecast_rates(b)).sum((-1, -2)).sum())
                   for b in DataLoader(dsh, batch_size=8, shuffle=False)]
            scores[f"heldout_nb_nll_per_window_h{h}d"] = sum(nll) / len(dsh)
    print(json.dumps(scores))
    (out / "heldout_scores.json").write_text(json.dumps(scores, indent=2))
    fc_loader = DataLoader(test_ds[horizons[0]], batch_size=len(test_times), shuffle=False)
    write_forecast(model, next(iter(fc_loader)), g, horizons, out/"forecast.dat", issue_times=test_times)

def write_forecast(model, batch, g, horizons, path, issue_times=None):
    """Write CSEP-style forecast files from one L0 forward pass per horizon (same latent,
    different horizon-conditioned decode -- the horizon-coherence check).

    One file per issue time (batch element) and horizon. Audit F23: the old version averaged
    rates and NB dispersions over a shuffled training batch, which is neither a forecast for
    any issue time nor the dispersion of the averaged counts. ``issue_times`` (one per batch
    element) name the files; without it the batch index is used.
    """
    model.eval()
    path = Path(path)
    n = batch["horizon_days"].shape[0]
    labels = [t.strftime("%Y%m%dT%H%M") for t in issue_times] if issue_times is not None else [f"i{i}" for i in range(n)]
    with torch.no_grad():
        for h in horizons:
            horizon_tensor = torch.full_like(batch["horizon_days"], float(h))
            rates_all, dispersion_all = model.forecast_rates(batch, horizon_days=horizon_tensor)
            for b in range(n):
                rates = rates_all[b].numpy(); dispersion = dispersion_all[b].numpy()
                rows=[]
                for c in range(g.n_cells):
                    i,j=divmod(c,g.n_lon); la0=g.min_lat+i*(g.max_lat-g.min_lat)/g.n_lat; lo0=g.min_lon+j*(g.max_lon-g.min_lon)/g.n_lon
                    for m in range(g.n_mag):
                        rows.append([lo0,lo0+(g.max_lon-g.min_lon)/g.n_lon,la0,la0+(g.max_lat-g.min_lat)/g.n_lat,0,700,
                                     g.magnitude_edges[m],g.magnitude_edges[m+1],float(rates[c,m]),float(dispersion[c,m])])
                hpath = path.with_name(f"{path.stem}_{labels[b]}_h{h}d{path.suffix}")
                hpath.write_text("# lon_min lon_max lat_min lat_max depth_min depth_max mag_min mag_max rate nb_dispersion\n"
                                  +"\n".join(" ".join(map(str,r)) for r in rows)+"\n")
    model.train()
if __name__ == "__main__": main()
