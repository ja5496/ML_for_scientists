# N-DNS comparison report: selection, tables, metricsboard file and the summary figure - Jake Abraham
"""
PLAIN WORDS
-----------
Reads runs/ndns/eval/*.csv (evaluate.py) and, if present, results/ndns/testset1/*.csv (score_testset1.py), and
writes results/ndns/:
  chosen.json              configuration picked on the VALIDATION set only (rule written inside)
  ndns_results.csv / .md   one row per system and test set; every quality number names its test set, and a
                           column says whether it is directly comparable to the README leaderboard
  inventory.csv            operations per stage (op-counting rule in evaluate.ops_tree)
  transient_results.csv    transient test set per condition and STR
  metricsboard_*.yml       entries in the schema of the repo's example_metricsboard_writeout.py
  ndns_comparison.png      SI-SNR vs power proxy, ours vs the README Track 1 table
Reference numbers: the labelled "Track 1 final results (Test Set 1)" table in the fork's README.

Usage:  python ndns/report.py            (selection runs automatically if chosen.json is missing)
        python ndns/report.py select     (selection only)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import evaluate as ev                    # noqa: E402
import official as off                   # noqa: E402

RES = HERE.parent / "results" / "ndns"
TS1 = RES / "testset1"
LOCAL = "local N-DNS-style test set (VCTK + FSD50K, 100 x 10 s)"

# README "Track 1 final results (Test Set 1)":
# SI-SNR, SI-SNRi data, OVRL, SIG, BAK, enc+dec ms, total ms, power proxy M-Ops/s, PDP M-Ops, params k, size KB
PUBLISHED = {
    "Baseline SDNN (Intel)": (12.26, 4.89, 2.70, 3.20, 3.45, 0.015, 32.015, 14.52, 0.46, 525, 465),
    "Microsoft NsNet2": (11.63, 4.26, 2.95, 3.26, 3.93, 0.024, 20.024, 136.13, 2.72, 2681, 10500),
    "Clairaudience model_S": (13.89, 6.52, 2.97, 3.28, 3.93, 0.03, 32.03, 29.24, 0.94, 521, 2084),
    "Clairaudience model_M": (14.71, 7.34, 3.05, 3.35, 3.97, 0.03, 32.03, 53.60, 1.72, 954, 3816),
    "Clairaudience model_L": (14.80, 7.43, 3.03, 3.33, 3.96, 0.03, 32.03, 74.10, 2.37, 1289, 5156),
    "Clairaudience model_XL": (15.20, 7.83, 3.07, 3.37, 3.99, 0.03, 32.03, 55.91, 1.79, 1798, 7192),
    "XTeam CTDNN": (13.52, 6.59, 2.97, 3.32, 3.86, 0.00, 32.00, 61.37, 0.49, 904.8, 3619),
    "SPANDEX 50% sparse SDNN": (12.16, 4.80, 2.70, 3.19, 3.46, 0.01, 32.01, 9.32, 0.30, 344, 305),
    "NECOTIS PSNN": (13.65, 6.26, 2.67, 2.92, 3.93, 0.00, 32.00, 105.17, 3.37, 1512, 5907),
    "Phase 3 Physics Conv SDNN": (12.59, 5.22, 2.74, 3.18, 3.59, 0.01, 32.01, 51.20, 1.64, 497, 1900),
}
TS1_NOISY = dict(si_snr=7.37, ovrl=2.43, sig=3.16, bak=2.69)
LABELS = {"S1": "Compact S1", "S2": "Compact S2", "S3": "Compact S3", "S1T": "Compact S1T", "S2x": "Compact S2x (S2, 2x training)",
          "S1d": "Compact S1d (S1 + 10k steps, LR decay)",
          "full_H28k": "Full model (not retrained)", "orig_RNN_8k": "Original RNN (not retrained)"}
MUST = dict(total_ms=40.0, proxy_M=60.0, params_k=1000.0)


def compact_keys():
    return sorted(p.name[len("proxy_val_"):-4] for p in ev.EV.glob("proxy_val_*.csv")
                  if p.name[len("proxy_val_"):-4] not in ("full_H28k", "orig_RNN_8k", "noisy"))


def compute(key):
    if key == "full_H28k":
        return ev.compute_full()
    if key == "orig_RNN_8k":
        return _compute_rnn()
    return ev.compute_compact(key)


def _compute_rnn():
    """Original RNN (Keshavarzi): 3-frame windows re-run every frame (LSTM 128/64 over 3 steps), 64 bands, 400 fps."""
    fps = 400.0
    per_window = 3 * (4 * 128 * (64 + 128) + 4 * 64 * (128 + 64)) + 64 * 64
    syn = per_window * fps
    neu = (3 * (128 + 64) + 64) * fps
    return dict(synops=syn, neuronops=neu, proxy=syn + 10 * neu, params=152_384, size_kb=4 * 152_384 / 1024,
                window=80, hop=40, n_fft=128, n_bands=64, fps=fps, parts={})


_ED = {}


def latency(comp, lag_ms):
    """data buffer (analysis window) + measured encoder+decoder time per frame + network lag (xcorr)."""
    k = (comp["window"], comp["hop"], comp["n_fft"], comp["n_bands"])
    if k not in _ED:
        _ED[k] = ev.encdec_ms_per_frame(*k)
    buf = 1000 * comp["window"] / 16000
    return buf, _ED[k], lag_ms, buf + _ED[k] + lag_ms


def select():
    """Pick the compact configuration with the best VALIDATION SI-SNR among those meeting the must targets on
    latency, power proxy and parameters (none of which depend on test data). Test sets are not read here."""
    rows = []
    for k in compact_keys():
        v = pd.read_csv(ev.EV / f"proxy_val_{k}.csv")
        c = compute(k)
        _, _, _, tot = latency(c, float(np.abs(v.lag_ms).mean()))
        rows.append(dict(key=k, val_si_snr=float(v.si_snr.mean()), total_ms=tot, proxy_M=c["proxy"] / 1e6,
                         params_k=c["params"] / 1e3))
    d = pd.DataFrame(rows)
    ok = d[(d.total_ms <= MUST["total_ms"]) & (d.proxy_M <= MUST["proxy_M"]) & (d.params_k <= MUST["params_k"])]
    best = ok.sort_values("val_si_snr", ascending=False).iloc[0]
    out = dict(key=best.key, rule="highest validation SI-SNR (proxy_val: 40 x 10 s, validation talkers + validation "
                                  "noise clips) among configurations with total latency <= 40 ms, power proxy <= 60 "
                                  "M-Ops/s and <= 1000k parameters; no test set was read",
               candidates=d.round(4).to_dict("records"), when=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    (RES / "chosen.json").write_text(json.dumps(out, indent=1))
    print("chosen on validation:", best.key, f"(val SI-SNR {best.val_si_snr:.2f} dB)")
    return best.key


def _row(key, d, test_set, comparable, noisy_mean, val=np.nan):
    comp = compute(key)
    buf, ed, net, tot = latency(comp, float(np.abs(d.lag_ms).mean()))
    return dict(
        system=LABELS.get(key, key), key=key, test_set=test_set,
        quality_comparable_to_leaderboard=comparable, ops_latency_params_comparable_to_leaderboard="yes",
        val_si_snr=val, si_snr=d.si_snr.mean(), si_snri_data=d.si_snr.mean() - noisy_mean,
        si_snri_encdec=(d.si_snr - d.si_snr_encdec).mean(), encdec_si_snr=d.si_snr_encdec.mean(),
        ovrl=d.ovrl.mean(), sig=d.sig.mean(), bak=d.bak.mean(),
        buffer_ms=buf, encdec_ms=ed, network_ms=net, total_ms=tot,
        synops_M=comp["synops"] / 1e6, neuronops_M=comp["neuronops"] / 1e6, proxy_M=comp["proxy"] / 1e6,
        pdp_proxy_M=comp["proxy"] / 1e6 * tot / 1000, params_k=comp["params"] / 1e3, size_kb=comp["size_kb"],
        n_clips=len(d))


def system_rows(keys):
    rows = []
    sets = [(ev.EV, "proxy_test_{}.csv", LOCAL, "no (different test set)")]
    if (TS1 / "noisy.csv").exists():
        run = json.loads((TS1 / "run.json").read_text()) if (TS1 / "run.json").exists() else {}
        part = run.get("partial", False)
        sets.append((TS1, "{}.csv", "N-DNS Test Set 1" + (" (PARTIAL)" if part else ""),
                     "no (partial run)" if part else "yes"))
    for folder, pat, name, comp_q in sets:
        nf = folder / pat.format("noisy")
        if not nf.exists():
            continue
        noisy = pd.read_csv(nf)
        nm = float(noisy.si_snr.mean())
        rows.append(dict(system="Noisy input", key="noisy", test_set=name, quality_comparable_to_leaderboard=comp_q,
                         si_snr=nm, ovrl=noisy.ovrl.mean(), sig=noisy.sig.mean(), bak=noisy.bak.mean(), n_clips=len(noisy)))
        for k in keys:
            f = folder / pat.format(k)
            if f.exists():
                vf = ev.EV / f"proxy_val_{k}.csv"
                val = float(pd.read_csv(vf).si_snr.mean()) if vf.exists() else np.nan
                rows.append(_row(k, pd.read_csv(f), name, comp_q, nm, val))
    return pd.DataFrame(rows)


METRICS = [("val_si_snr", "Validation SI-SNR (dB)", "local validation set (40 x 10 s)", "no", 2),
           ("si_snr", "SI-SNR (dB)", "@", "@", 2), ("si_snri_data", "SI-SNRi over noisy (dB)", "@", "@", 2),
           ("si_snri_encdec", "SI-SNRi over enc+dec (dB)", "@", "@", 2), ("ovrl", "DNSMOS OVRL", "@", "@", 2),
           ("sig", "DNSMOS SIG", "@", "@", 2), ("bak", "DNSMOS BAK", "@", "@", 2),
           ("buffer_ms", "Latency: data buffer (ms)", "-", "yes", 2),
           ("encdec_ms", "Latency: enc+dec compute (ms)", "-", "yes (CPU-timed)", 3),
           ("network_ms", "Latency: network lag (ms)", "@", "yes", 2), ("total_ms", "Latency: total (ms)", "-", "yes", 2),
           ("synops_M", "SynOPS (M/s)", "-", "yes", 2), ("neuronops_M", "NeuronOPS (M/s)", "-", "yes", 3),
           ("proxy_M", "Power proxy (M-Ops/s)", "-", "yes", 2), ("pdp_proxy_M", "PDP proxy (M-Ops)", "-", "yes", 3),
           ("params_k", "Parameters (k)", "-", "yes", 1), ("size_kb", "Size (KB, fp32)", "-", "yes", 1)]


def markdown_table(t):
    """Metrics as rows, systems as columns, with the test set and leaderboard comparability of each number."""
    out = []
    for ts, g in t.groupby("test_set", sort=False):
        g = g.set_index("system")
        cols = list(g.index)
        comp_q = g.quality_comparable_to_leaderboard.iloc[0]
        out.append(f"\n**Quality numbers on: {ts}**\n")
        out.append("| Metric | Test set | Comparable to leaderboard | " + " | ".join(cols) + " |")
        out.append("|---|---|---|" + "---:|" * len(cols))
        for key, lab, tset, comp, nd in METRICS:
            if key not in g:
                continue
            tset = ts if tset == "@" else tset
            comp = comp_q if comp == "@" else comp
            vals = ["" if pd.isna(g.loc[c, key]) else f"{g.loc[c, key]:.{nd}f}" for c in cols]
            out.append(f"| {lab} | {tset} | {comp} | " + " | ".join(vals) + " |")
    return "\n".join(out) + "\n"


def published_table():
    rows = [dict(entry=k, si_snr=v[0], si_snri_data=v[1], ovrl=v[2], sig=v[3], bak=v[4], encdec_ms=v[5], total_ms=v[6],
                 proxy_M=v[7], pdp_proxy_M=v[8], params_k=v[9], size_kb=v[10], test_set="N-DNS Test Set 1",
                 source="fork README, Track 1 final results") for k, v in PUBLISHED.items()]
    return pd.DataFrame(rows)


def transient_table(keys):
    out = []
    for n in keys:
        f = ev.EV / f"transient_{n}.csv"
        if f.exists():
            d = pd.read_csv(f)
            g = d.groupby(["cond", "str_db"]).agg(si_snr=("si_snr", "mean"), si_snr_noisy=("si_snr_noisy", "mean"),
                                                  stoi=("stoi", "mean"), stoi_noisy=("stoi_noisy", "mean"),
                                                  peak_reduction_db=("peak_reduction_db", "mean"),
                                                  speech_change_db=("speech_change_db", "mean"), n=("si_snr", "size"))
            out.append(g.reset_index().assign(system=LABELS.get(n, n), key=n,
                                              test_set="transient test set (held-out types + crinkling)"))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def figure(t, chosen, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from money_plot import INK, INK_2, SURFACE, _style_axes
    BLUE, GREY, LIGHT = "#2a78d6", "#52514e", "#b8b6b0"
    has_ts1 = (t.test_set == "N-DNS Test Set 1").any()
    ts = "N-DNS Test Set 1" if has_ts1 else LOCAL
    tt = t[t.test_set == ts]
    fig, ax = plt.subplots(figsize=(8.4, 5.2), facecolor=SURFACE)
    _style_axes(ax)
    ax.set_xscale("log")
    # label offsets (points) and alignment, placed by hand to avoid collisions
    named = {"Baseline SDNN (Intel)": (8, 0, "left", "center"), "Clairaudience model_S": (-8, 4, "right", "bottom"),
             "Clairaudience model_XL": (8, 3, "left", "bottom"), "Microsoft NsNet2": (-8, -6, "right", "top")}
    for name, v in PUBLISHED.items():
        si, sii, lat, px = v[0], v[1], v[6], v[7]
        if name in named:
            ax.plot(px, si, "s", ms=9, color=GREY, mec=SURFACE, mew=1.2, zorder=4)
            dx, dy, ha, va = named[name]
            ax.annotate(f"{name.replace(' (Intel)', '')}\n{px:.1f} M-Ops/s, {lat:.0f} ms, +{sii:.1f} dB",
                        (px, si), xytext=(dx, dy), textcoords="offset points", fontsize=8.2, color=INK_2, va=va, ha=ha)
        else:
            ax.plot(px, si, "s", ms=6, color=LIGHT, mec=SURFACE, mew=1.0, zorder=3)
    ours = tt[~tt.key.isin(["noisy", "orig_RNN_8k"])]
    # labelled points and their label placement (offset points, alignment), placed by hand to avoid collisions
    # the efficient option: the best-validation member of the S1 family (same compute)
    fam = tt[tt.key.isin(["S1", "S1d"])].sort_values("val_si_snr", ascending=False)
    eff = fam.key.iloc[0] if len(fam) else "S1"
    place = {eff: (-10, 0, "right", "center"), "full_H28k": (-10, 5, "right", "bottom")}
    place[chosen] = (12, -2, "left", "bottom")
    for _, r in ours.iterrows():
        main = r.key == chosen
        if r.key not in place:
            ax.plot(r.proxy_M, r.si_snr, "o", ms=7, mfc=SURFACE, mec=BLUE, mew=1.4, zorder=5)
            continue
        ax.plot(r.proxy_M, r.si_snr, "o", ms=11 if main else 8, mfc=BLUE if main else SURFACE, mec=BLUE,
                mew=2.0, zorder=6)
        lab = (f"Ours, compact {r.key}" + (" (chosen)" if main else "")) if r.key != "full_H28k" else \
            "Ours, full model (not retrained)"
        dx, dy, ha, va = place[r.key]
        ax.annotate(f"{lab}\n{r.proxy_M:.1f} M-Ops/s, {r.total_ms:.0f} ms, +{r.si_snri_data:.1f} dB",
                    (r.proxy_M, r.si_snr), xytext=(dx, dy), textcoords="offset points", fontsize=8.4, color=INK,
                    va=va, ha=ha, fontweight="bold" if main else "normal")
    nz = float(tt[tt.key == "noisy"].si_snr.iloc[0])
    ax.set_xlim(4, 400)
    ax.axhline(nz, color=BLUE, lw=1.0, ls=(0, (3, 3)), zorder=1)
    ax.annotate(f"noisy input, {'Test Set 1' if has_ts1 else 'our test set'} ({nz:.2f} dB)", (4.3, nz), xytext=(0, -3),
                textcoords="offset points", fontsize=8, color=BLUE, va="top")
    if not has_ts1:
        ax.axhline(TS1_NOISY["si_snr"], color=GREY, lw=1.0, ls=(0, (3, 3)), zorder=1)
        ax.annotate(f"noisy input, Test Set 1 ({TS1_NOISY['si_snr']:.2f} dB)", (4.3, TS1_NOISY["si_snr"]), xytext=(0, 3),
                    textcoords="offset points", fontsize=8, color=GREY, va="bottom")
    ax.plot([], [], "s", ms=8, color=GREY, label="Published Track 1 entries (Test Set 1, README)")
    ax.plot([], [], "o", ms=8, mfc=BLUE, mec=BLUE, label="Ours" + ("" if has_ts1 else " (local N-DNS-style test set)"))
    ax.plot([], [], "o", ms=6, mfc=SURFACE, mec=BLUE, mew=1.4, label="Our other settings")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=8.4, labelcolor=INK)
    ax.set_xlabel("Power proxy, M-Ops/s (log scale; left = cheaper)", fontsize=10.2, color=INK)
    ax.set_ylabel("SI-SNR of output (dB; higher = cleaner)", fontsize=10.2, color=INK)
    ax.set_ylim(min(nz, TS1_NOISY["si_snr"]) - 1.0, 16.3)
    ax.set_title("N-DNS Track 1: speech quality vs compute", loc="left", fontsize=11.5, color=INK, fontweight="bold",
                 pad=48)
    note = ("Labels: power proxy, total latency, SI-SNR gain over the noisy input of the same test set.\n"
            "Compute, latency and parameters follow N-DNS counting rules and compare directly."
            + ("" if has_ts1 else "\nOur SI-SNR is from a local N-DNS-style test set, not Test Set 1: heights compare "
               "only roughly (dashed: each set's noisy input)."))
    ax.text(0, 1.015, note, transform=ax.transAxes, fontsize=8.2, color=INK_2, va="bottom")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def metricsboard(t, keys, path, label):
    entries = []
    for k in keys:
        r = t[t.key == k]
        if not len(r):
            continue
        r = r.iloc[0]
        entries.append({
            "team": "hearing_project", "model": f"{r.system} [quality: {label}]",
            "date": time.strftime("%Y-%m-%d", time.gmtime()),
            "SI-SNR": round(float(r.si_snr), 3), "SI-SNRi_data": round(float(r.si_snri_data), 3),
            "SI-SNRi_enc+dec": round(float(r.si_snri_encdec), 3),
            "MOS_ovrl": round(float(r.ovrl), 3), "MOS_sig": round(float(r.sig), 3), "MOS_bak": round(float(r.bak), 3),
            "latency_enc+dec_ms": round(float(r.encdec_ms), 4), "latency_total_ms": round(float(r.total_ms), 3),
            "power_proxy_Ops/s": int(round(float(r.proxy_M) * 1e6)), "PDP_proxy_Ops": int(round(float(r.pdp_proxy_M) * 1e6)),
            "params": int(round(float(r.params_k) * 1e3)), "size_kilobytes": round(float(r.size_kb), 1),
            "model_path": {"full_H28k": "results/stage7/weights/H_28k/seed0/best.pkl",
                           "orig_RNN_8k": "results/stage6/weights/C_long/seed0/best.pkl"}.get(k, f"results/ndns/checkpoints/{k}.pkl")})
    off.write_metricsboard(entries, path)


def inventory(keys):
    """Per-stage multiply-accumulates per frame and per second for the full model and each compact configuration."""
    rows = []
    for key in ["full_H28k"] + [k for k in keys if k not in ("full_H28k", "orig_RNN_8k")]:
        c = compute(key)
        fps, nb, nf, w = c["fps"], c["n_bands"], c["n_fft"], c["window"]
        bins = nf // 2 + 1
        fft = 2 * nf * np.log2(nf)
        enc = w + fft + 2 * bins + nb * bins                     # window, FFT, |X|^2, band energies (not charged)
        dec = nb * bins + 2 * bins + fft + w + w // 2             # gains, multiply, iFFT, window, overlap-add (not charged)
        r = dict(system=LABELS.get(key, key), frame_rate=fps, window_ms=1000 * w / 16000, hop_ms=1000 * c["hop"] / 16000,
                 bands=nb, params_k=c["params"] / 1e3, size_kb=c["size_kb"], encoder_macs_per_frame=enc,
                 decoder_macs_per_frame=dec)
        for k, v in c["parts"].items():
            r[f"{k}_macs_per_frame"] = v / fps
        r.update(synops_M_per_s=c["synops"] / 1e6, neuronops_M_per_s=c["neuronops"] / 1e6, power_proxy_M=c["proxy"] / 1e6)
        rows.append(r)
    return pd.DataFrame(rows)


WARM_START = {"S1T": ("S1", 8000),   # S1T began from S1's checkpoint at step 8,000 (verified by its validation loss)
              "S2x": ("S2", 10600),  # S2x continues S2 from its best checkpoint (step 10,600) on new mixtures (seed 1)
              "S1d": ("S1", 20000)}  # S1d continues S1 from step 20,000 with the learning rate decaying to 0 (seed 2)
SERIES = {"S1": "#2a78d6", "S1T": "#eb6834", "S2": "#1baf7a", "S3": "#eda100", "S2x": "#e87ba4", "S1d": "#008300"}  # categorical slots 1-6


def export_runs(keys, chosen):
    """Reproducibility material: checkpoints, configs, training arguments and curves of every compact run."""
    import shutil
    ck = RES / "checkpoints"; ck.mkdir(exist_ok=True)
    for k in keys:
        d = ev.cm.OUT / k
        shutil.copy(d / "best.pkl", ck / f"{k}.pkl")
        if (d / "init.txt").exists():
            src = Path((d / "init.txt").read_text().split("warm start from ")[1].strip())
            shutil.copy(src, ck / f"{k}_init_{src.stem}.pkl")
        for f in ("cfg.json", "history.json", "train_args.json", "init.txt", "stopped.txt", "checks.txt"):
            if (d / f).exists():
                shutil.copy(d / f, ck / f"{k}_{f}")
    curves(keys, chosen)


def _stopped_by(k, h):
    d = ev.cm.OUT / k
    if (d / "stopped.txt").exists():
        return "stopped early (CPU for S1T)"
    budget = json.loads((d / "train_args.json").read_text())["minutes"] if (d / "train_args.json").exists() else None
    if h[-1]["step"] >= 20000 or (budget and h[-1]["minutes"] < budget - 1):
        return f"{h[-1]['step']:,}-step cap"
    return "time budget"


def curves(keys, chosen):
    """Training and validation loss, and validation SI-SNR, against training step for every compact run;
    plus a table of how much the best validation numbers moved over the last 2,000 steps."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from money_plot import INK, INK_2, SURFACE, _style_axes
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=SURFACE)
    for a in (a1, a2):
        _style_axes(a)
    trend = []
    for k in keys:
        h = json.loads((ev.cm.OUT / k / "history.json").read_text())
        off = WARM_START.get(k, (None, 0))[1]
        st = np.array([r["step"] for r in h]) + off
        vl, tl, vs = (np.array([r[f] for r in h]) for f in ("val_loss", "train_loss", "val_sisnr"))
        col = SERIES.get(k, INK_2)
        lw = 2.2 if k == chosen else 1.5
        a1.plot(st, tl, color=col, lw=1.0, alpha=0.35)
        a1.plot(st, vl, color=col, lw=lw, label=LABELS.get(k, k) + (" (chosen)" if k == chosen else ""))
        a2.plot(st, vs, color=col, lw=lw)
        a2.annotate(k, (st[-1], vs[-1]), xytext=(5, -8 if k == "S1T" else 3), textcoords="offset points", fontsize=9,
                    color=INK, va="center")
        if off:
            a1.plot(st[0] - 200, vl[0], "o", ms=5, color=col)
        bl, bs = np.minimum.accumulate(vl), np.maximum.accumulate(vs)
        j = np.searchsorted(st, st[-1] - 2000)
        trend.append(dict(config=k, steps=int(st[-1]), minutes=round(h[-1]["minutes"], 1),
                          best_val_loss=round(float(bl[-1]), 5), best_val_sisnr=round(float(bs[-1]), 3),
                          val_loss_drop_last_2k_steps_pct=round(100 * float(bl[j] - bl[-1]) / float(bl[j]), 2),
                          val_sisnr_gain_last_2k_steps_db=round(float(bs[-1] - bs[j]), 3),
                          stopped_by=_stopped_by(k, h)))
    a1.set_ylabel("loss (mask MSE - 0.001 x SI-SNR)", fontsize=9.5, color=INK)
    a1.set_title("Loss: validation (solid), training (faint)", loc="left", fontsize=10.5, color=INK, fontweight="bold")
    a2.set_ylabel("validation SI-SNR (dB)", fontsize=9.5, color=INK)
    a2.set_title("Validation SI-SNR", loc="left", fontsize=10.5, color=INK, fontweight="bold")
    a1.set_ylim(None, 0.075)
    for a in (a1, a2):
        a.set_xlabel("training step (S1T and S1d continue S1; S2x continues S2)", fontsize=9.5, color=INK)
    a1.legend(frameon=False, fontsize=8.8, labelcolor=INK_2, loc="upper right")
    fig.text(0.01, -0.04, "Validation: 64 fixed 4-s mixtures from validation talkers and validation noise clips, scored "
                          "every 200 steps. S1T's training loss is higher because half its mixtures also contain a "
                          "transient.", fontsize=8.5, color=INK_2)
    fig.tight_layout()
    fig.savefig(RES / "training_curves.png", dpi=170, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    pd.DataFrame(trend).to_csv(RES / "training_trend.csv", index=False)
    return pd.DataFrame(trend)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    chosen = json.loads((RES / "chosen.json").read_text())["key"] if (RES / "chosen.json").exists() else select()
    keys = compact_keys() + ["full_H28k", "orig_RNN_8k"]
    t = system_rows(keys)
    t.to_csv(RES / "ndns_results.csv", index=False)
    (RES / "ndns_results.md").write_text(markdown_table(t))
    published_table().to_csv(RES / "published_track1_test_set_1.csv", index=False)
    inventory(keys).to_csv(RES / "inventory.csv", index=False)
    tt = transient_table(keys)
    tt.to_csv(RES / "transient_results.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.drop(columns=["quality_comparable_to_leaderboard", "ops_latency_params_comparable_to_leaderboard"],
                 errors="ignore").round(3).to_string())
    print(tt.round(3).to_string())
    figure(t, chosen, RES / "ndns_comparison.png")
    export_runs(compact_keys(), chosen)
    metricsboard(t[t.test_set == LOCAL], [chosen, "full_H28k"], RES / "metricsboard_track_1_local_test_set.yml",
                 "local N-DNS-style test set, not Test Set 1")
    ts1 = t[t.test_set == "N-DNS Test Set 1"]
    if len(ts1):
        metricsboard(ts1, [chosen, "full_H28k"], RES / "metricsboard_track_1_test_set_1.yml", "N-DNS Test Set 1")


if __name__ == "__main__":
    if sys.argv[1:] == ["select"]:
        RES.mkdir(parents=True, exist_ok=True)
        select()
    else:
        main()
