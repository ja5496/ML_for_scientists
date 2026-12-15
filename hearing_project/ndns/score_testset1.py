# One-command scoring on the official N-DNS Test Set 1 (once the data folder exists) - Jake Abraham
"""
PLAIN WORDS
-----------
When Test Set 1 has been extracted to
    external/IntelNeuromorphicDNSChallenge/data/MicrosoftDNS_4_ICASSP/test_set_1/   (noisy/ clean/ noise/)
run
    python ndns/score_testset1.py
It loads the clips with the repo's own audio_dataloader.DNSAudio, runs each system, scores SI-SNR with the repo's
snr.py and DNSMOS with the repo's dnsmos.py, writes results/ndns/testset1/<system>.csv, and then rebuilds the
results table, figure and metricsboard (report.py), where these rows are marked comparable to the leaderboard.
Systems scored by default: the configuration chosen on validation (results/ndns/chosen.json), every other compact
configuration that was trained, and the full model (not retrained). Run once, at the end; never tune on it.

Options:  --root DIR       a different extraction folder (must contain noisy/, clean/, noise/)
          --systems A B    only these systems (compact run names, full_H28k, orig_RNN_8k)
          --limit N        first N clips only (such a run is labelled partial and not marked comparable)
          --out DIR        dry run: write CSVs to DIR, do not touch results/
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))

import compact as cm                  # noqa: E402
import evaluate as ev                 # noqa: E402
import official as off                # noqa: E402

RES = HERE.parent / "results" / "ndns"
DEFAULT_ROOT = off.REPO / "data" / "MicrosoftDNS_4_ICASSP" / "test_set_1"


def make_system(name):
    if name == "full_H28k":
        return ev.Full(name, cm.CFG.out_dir / "stage1" / "H_28k" / "seed0" / "best.pkl")
    if name == "orig_RNN_8k":
        return ev.Full(name, cm.CFG.out_dir / "stage1" / "C_long" / "seed0" / "best.pkl")
    return ev.Compact(name)


def default_systems():
    names = sorted(p.parent.name for p in cm.OUT.glob("*/best.pkl") if (p.parent / "cfg.json").exists()
                   and p.parent.name not in ("eval", "init"))
    return names + ["full_H28k"]


def score(sys_, ds, idx, chunk=16):
    rows = []
    for c0 in range(0, len(idx), chunk):
        items = [ds[i] for i in idx[c0: c0 + chunk]]
        xs = [np.asarray(it[0], np.float32) for it in items]
        Ms = sys_.masks(xs, batch=4)
        for (noisy, clean, noise, meta), x, M, i in zip(items, xs, Ms, idx[c0: c0 + chunk]):
            y = sys_.enhance(x, M)
            ed = sys_.enhance(x, np.ones_like(M))
            o, s, b = off.dnsmos(y)
            rows.append(dict(system=sys_.name, clip=int(i), snr_db=meta["snr"], target_level=meta["target_level"],
                             si_snr=off.si_snr(clean, y), si_snr_noisy=off.si_snr(clean, noisy),
                             si_snr_encdec=off.si_snr(clean, ed), lag_ms=ev.xcorr_lag_ms(clean, y),
                             ovrl=o, sig=s, bak=b))
    return pd.DataFrame(rows)


def score_noisy(ds, idx):
    rows = []
    for i in idx:
        noisy, clean, noise, meta = ds[i]
        o, s, b = off.dnsmos(noisy)
        rows.append(dict(system="noisy", clip=int(i), snr_db=meta["snr"], si_snr=off.si_snr(clean, noisy),
                         si_snr_noisy=off.si_snr(clean, noisy), si_snr_encdec=np.nan, lag_ms=0.0, ovrl=o, sig=s, bak=b))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--systems", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None, help="write CSVs here instead of results/ndns/testset1 and skip the report "
                                                "(for dry runs on stand-in data)")
    a = ap.parse_args()
    root = Path(a.root)
    if not (root / "noisy").is_dir():
        sys.exit(f"Test Set 1 not found: expected {root}/noisy/, clean/, noise/ "
                 "(extract the release files to external/IntelNeuromorphicDNSChallenge/data/MicrosoftDNS_4_ICASSP/)")
    ds = off.dns_audio(root)
    idx = list(range(len(ds)))[: a.limit]
    out = Path(a.out) if a.out else RES / "testset1"
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(root=str(root), n_clips=len(idx), n_available=len(ds), partial=a.limit is not None,
                dnsmos_model=str(off.ONNX), dnsmos_sha256=off.ONNX_SHA256, started=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    print(f"Test Set 1: {len(idx)} of {len(ds)} clips from {root}", flush=True)
    score_noisy(ds, idx).to_csv(out / "noisy.csv", index=False)
    for name in (a.systems or default_systems()):
        t0 = time.time()
        score(make_system(name), ds, idx).to_csv(out / f"{name}.csv", index=False)
        print(f"  {name}: scored in {time.time() - t0:.0f} s", flush=True)
    (out / "run.json").write_text(json.dumps(meta, indent=1))
    if not a.out:
        import report
        report.main()
