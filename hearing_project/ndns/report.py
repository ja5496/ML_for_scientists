# N-DNS comparison report: tables, leaderboard-style file and the summary figure - Jake Abraham
"""
Reads runs/ndns/eval/*.csv (from evaluate.py) and writes results/ndns/: results tables (markdown + CSV),
the transient-set table, a leaderboard-style YAML and ndns_comparison.png (SI-SNR vs power proxy).
Published numbers are copied from the project brief (N-DNS Test Set 1); they could not be re-checked
against their sources from this session.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import evaluate as ev                    # noqa: E402

RES = HERE.parent / "results" / "ndns"

# name: (SI-SNR dB, DNSMOS OVRL, total latency ms, power proxy M-Ops/s, params k, note)
PUBLISHED = {
    "SDNN baseline": (12.50, 2.71, 32.04, 14.54, 525, "N-DNS paper"),
    "NsNet2": (11.89, 2.95, 20.02, 136.13, 2681, "N-DNS paper"),
    "DPSNN": (14.60, 2.89, 5.0, 180.4, 1320, "Sun & Bohte 2024"),
    "DRN-DNS (preprint)": (15.73, 3.07, 32.02, 47.49, 922, "Hao et al. 2026"),
}
LABELS = {"S1": "Compact S1", "S2": "Compact S2", "S3": "Compact S3", "full_H28k": "Full model (not retrained)",
          "orig_RNN_8k": "Original RNN (not retrained)"}


def system_rows(names):
    noisy = pd.read_csv(ev.EV / "proxy_test_noisy.csv")
    rows = []
    for n in names:
        f = ev.EV / f"proxy_test_{n}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        if n.startswith("S"):
            comp = ev.compute_compact(n)
            vf = ev.EV / f"proxy_val_{n}.csv"
            val = pd.read_csv(vf).si_snr.mean() if vf.exists() else np.nan
        elif n == "full_H28k":
            comp, val = ev.compute_full(), np.nan
        else:
            comp, val = _compute_rnn(), np.nan
        buf = 1000 * comp["window"] / 16000
        ed = ev.encdec_ms_per_frame(comp["window"], comp["hop"], comp["n_fft"], comp["n_bands"])
        net = float(np.abs(d.lag_ms).mean())
        total = buf + ed + net
        rows.append(dict(
            system=LABELS.get(n, n), key=n, params_k=comp["params"] / 1e3, size_kb=comp["size_kb"],
            synops_M=comp["synops"] / 1e6, neuronops_M=comp["neuronops"] / 1e6, proxy_M=comp["proxy"] / 1e6,
            pdp_proxy_M=comp["proxy"] / 1e6 * total / 1000, buffer_ms=buf, encdec_ms=ed, network_ms=net, total_ms=total,
            val_si_snr=val, si_snr=d.si_snr.mean(), dsi_snr_noisy=(d.si_snr - d.si_snr_noisy).mean(),
            dsi_snr_encdec=(d.si_snr - d.si_snr_encdec).mean(), encdec_si_snr=d.si_snr_encdec.mean(),
            ovrl=d.ovrl.mean(), sig=d.sig.mean(), bak=d.bak.mean()))
    t = pd.DataFrame(rows)
    nz = dict(system="Noisy input", key="noisy", si_snr=noisy.si_snr.mean(), ovrl=noisy.ovrl.mean(), sig=noisy.sig.mean(),
              bak=noisy.bak.mean())
    return pd.concat([pd.DataFrame([nz]), t], ignore_index=True)


def _compute_rnn():
    """Original RNN (C, Keshavarzi): 3-frame windows re-run every frame (LSTM 128/64 over 3 steps), 64 bands, 400 fps."""
    fps = 400.0
    per_window = 3 * (4 * 128 * (64 + 128) + 4 * 64 * (128 + 64)) + 64 * 64
    syn = per_window * fps
    neu = (3 * (128 + 64) + 64) * fps
    return dict(synops=syn, neuronops=neu, proxy=syn + 10 * neu, params=152_384, size_kb=4 * 152_384 / 1024,
                window=80, hop=40, n_fft=128, n_bands=64)


def transient_table(names):
    out = []
    for n in names:
        f = ev.EV / f"transient_{n}.csv"
        if f.exists():
            d = pd.read_csv(f)
            g = d.groupby(["cond", "str_db"]).agg(si_snr=("si_snr", "mean"), si_snr_noisy=("si_snr_noisy", "mean"),
                                                  stoi=("stoi", "mean"), stoi_noisy=("stoi_noisy", "mean"),
                                                  peak_reduction_db=("peak_reduction_db", "mean"),
                                                  speech_change_db=("speech_change_db", "mean"), n=("si_snr", "size"))
            out.append(g.reset_index().assign(system=LABELS.get(n, n)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def figure(t, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from money_plot import INK, INK_2, MUTED, SURFACE, _style_axes
    BLUE, GREY = "#2a78d6", "#52514e"
    fig, ax = plt.subplots(figsize=(8.2, 5.0), facecolor=SURFACE)
    _style_axes(ax)
    ax.set_xscale("log")
    for name, (si, _, lat, px, _, _) in PUBLISHED.items():
        ax.plot(px, si, "s", ms=9, color=GREY, mec=SURFACE, mew=1.2, zorder=4)
        ax.annotate(f"{name}\n{lat:.0f} ms", (px, si), xytext=(7, -2), textcoords="offset points", fontsize=8.5,
                    color=INK_2, va="top")
    ours = t[t.key != "noisy"]
    for _, r in ours.iterrows():
        ax.plot(r.proxy_M, r.si_snr, "o", ms=10, mfc=SURFACE, mec=BLUE, mew=2.2, zorder=5)
        ax.annotate(f"{r.system}\n{r.total_ms:.1f} ms", (r.proxy_M, r.si_snr), xytext=(7, -2), textcoords="offset points",
                    fontsize=8.5, color=INK, va="top")
    nz = float(t[t.key == "noisy"].si_snr.iloc[0])
    ax.axhline(nz, color=BLUE, lw=1.0, ls=(0, (3, 3)), zorder=1)
    ax.annotate(f"noisy input, our test set ({nz:.1f} dB)", (ax.get_xlim()[0] * 1.05 if ax.get_xlim()[0] > 0 else 3, nz),
                xytext=(0, 4), textcoords="offset points", fontsize=8.5, color=BLUE)
    ax.plot([], [], "s", ms=8, color=GREY, label="Published, N-DNS Test Set 1")
    ax.plot([], [], "o", ms=8, mfc=SURFACE, mec=BLUE, mew=2, label="Ours, local N-DNS-style test set (not Test Set 1)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    ax.set_xlabel("Power proxy (M-Ops/s, log scale; lower is cheaper)", fontsize=10.5, color=INK)
    ax.set_ylabel("SI-SNR of output (dB)", fontsize=10.5, color=INK)
    lo = min(nz, ours.si_snr.min(), 11) - 1
    ax.set_ylim(lo, max(16.5, ours.si_snr.max() + 1))
    ax.set_xlim(5, 600)
    ax.set_title("Quality vs compute, N-DNS Track 1 metrics", loc="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.text(0.125, 0.955, "Labels give total latency. Our SI-SNR comes from a different test set, so compare heights "
                           "only roughly; compute and latency are comparable.", fontsize=8.5, color=INK_2)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def leaderboard(t, key, path):
    r = t[t.key == key].iloc[0]
    lines = [f"# Leaderboard-style entry (format approximated; the repository's example_metricsboard_writeout.py was not",
             f"# reachable). Quality is on a LOCAL N-DNS-style test set, not Test Set 1.",
             f"- team: hearing_project", f"  model: {r.system}",
             f"  si_snr_db: {r.si_snr:.2f}", f"  si_snr_improvement_over_noisy_db: {r.dsi_snr_noisy:.2f}",
             f"  si_snr_improvement_over_encdec_db: {r.dsi_snr_encdec:.2f}",
             f"  dnsmos_ovrl: {r.ovrl:.2f}", f"  dnsmos_sig: {r.sig:.2f}", f"  dnsmos_bak: {r.bak:.2f}",
             f"  latency_buffer_ms: {r.buffer_ms:.2f}", f"  latency_encdec_ms: {r.encdec_ms:.3f}",
             f"  latency_network_ms: {r.network_ms:.2f}", f"  latency_total_ms: {r.total_ms:.2f}",
             f"  synops_per_s: {r.synops_M * 1e6:.0f}", f"  neuronops_per_s: {r.neuronops_M * 1e6:.0f}",
             f"  power_proxy_ops_per_s: {r.proxy_M * 1e6:.0f}", f"  pdp_proxy_ops: {r.pdp_proxy_M * 1e6:.0f}",
             f"  params: {r.params_k * 1e3:.0f}", f"  size_kb: {r.size_kb:.1f}"]
    path.write_text("\n".join(lines) + "\n")


def inventory(names):
    """Per-stage multiply-accumulates per frame and per second for the full model and each compact configuration."""
    rows = []
    systems = [("full_H28k", ev.compute_full())] + [(n, ev.compute_compact(n)) for n in names
                                                    if (ev.cm.OUT / n / "best.pkl").exists()]
    for key, c in systems:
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
        r.update(denoiser_M_macs_per_s=c["synops"] / 1e6, neuronops_M_per_s=c["neuronops"] / 1e6,
                 power_proxy_M=c["proxy"] / 1e6)
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    RES.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or ["S1", "S2", "S3", "full_H28k", "orig_RNN_8k"]
    t = system_rows(names)
    t.to_csv(RES / "ndns_results.csv", index=False)
    inv = inventory([n for n in names if n.startswith("S")])
    inv.to_csv(RES / "inventory.csv", index=False)
    print(inv.round(2).T.to_string())
    tt = transient_table(names)
    tt.to_csv(RES / "transient_results.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(3).to_string())
    print(tt.round(3).to_string())
    figure(t, RES / "ndns_comparison.png")
    chosen = json.loads((RES / "chosen.json").read_text())["key"] if (RES / "chosen.json").exists() else None
    if chosen:
        leaderboard(t, chosen, RES / "metricsboard_track_1_local.yml")
