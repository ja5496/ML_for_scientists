# N-DNS-style measurement harness for the compact and full models - Jake Abraham
"""
PLAIN WORDS
-----------
Scores a denoiser the way Intel N-DNS Track 1 does, on the data this session can reach:
  quality   SI-SNR of the output vs clean speech, SI-SNR improvement over the noisy input and over
            encode+decode alone (mask fixed at 1), DNSMOS OVRL / SIG / BAK - both computed with the N-DNS
            repository's own snr.py and dnsmos.py (see official.py);
  latency   data buffer (= analysis window) + measured encoder+decoder time per frame + network lag
            (lag of the maximum cross-correlation between clean speech and output);
  compute   SynOPS = multiply-accumulates performed in the denoiser per second of audio,
            NeuronOPS = unit state updates per second, power proxy = SynOPS + 10 x NeuronOPS.
Test Set 1 is not available here, so quality is measured on a local test set synthesised the N-DNS way
(speech + background noise, SNR uniform -5..20 dB, speech level -35..-15 dBFS, 16 kHz, 16-bit) from held-out
VCTK talkers and held-out FSD50K noise clips. It is NOT Test Set 1 (score that with score_testset1.py).
Also scores the transient test set (held-out transient types + crinkling at STR -5 / -10 / -15 dB).

Usage:  python ndns/evaluate.py build | noisy | full | compact S1
"""
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))

import compact as cm                     # noqa: E402
import official as off                   # noqa: E402  (repo snr.py / dnsmos.py)

EV = cm.OUT / "eval"
EV.mkdir(parents=True, exist_ok=True)
FS = 16_000
STR_SET = (-5.0, -10.0, -15.0)


###########################################################
#                        TEST SETS                        #
###########################################################

def build_proxy(split="test", n=100, seconds=10.0, seed=2026):
    """n clips of `seconds`: concatenated held-out utterances + looped held-out noise, N-DNS mixing ranges."""
    rng = np.random.default_rng(seed)
    sp = [c for c in cm.load_clips(f"speech_{split}") if len(c) > 8000]
    no = cm.noise_split(split)
    L = int(seconds * FS)
    X, S, V, snr = [], [], [], []
    for _ in range(n):
        parts, tot = [], 0
        while tot < L:
            u = sp[rng.integers(len(sp))]
            parts += [u, np.zeros(int(0.2 * FS), np.float32)]; tot += len(u) + int(0.2 * FS)
        s = np.concatenate(parts)[:L]
        v = cm._crop_loop(rng, no[rng.integers(len(no))], L)
        r = rng.uniform(-5, 20)
        x, s, v = cm.mix(rng, s, v, r, rng.uniform(-35, -15))
        X.append(x); S.append(s); V.append(v); snr.append(r)
    np.savez(EV / f"proxy_{split}.npz", x=np.stack(X), s=np.stack(S), v=np.stack(V), snr=np.array(snr))


def load_proxy(split="test"):
    """16-bit PCM like the N-DNS WAV files (x and s quantised separately, as the synthesizer writes them)."""
    z = np.load(EV / f"proxy_{split}.npz")
    x, s = cm.q16(z["x"]), cm.q16(z["s"])
    return x, s, x - s, z["snr"]


def transient_set():
    """Held-out transient types (unseen) + crinkling (grandma), STR -5/-10/-15 dB, 100 mixtures per cell."""
    import data_mixing as dm
    corpus = dm.load_corpus()
    rows = json.load(open(cm.CFG.out_dir / "stage1" / "recipes.json"))["rows"]
    keep, cnt = [], {}
    for r in rows:
        k = (r["cond"], float(r["str_db"]))
        if r["set"] == "test" and r["cond"] in ("unseen", "grandma") and k[1] in STR_SET and cnt.get(k, 0) < 100:
            cnt[k] = cnt.get(k, 0) + 1
            keep.append(r)
    out = []
    for r in keep:
        m = dm.realise(corpus, r)
        out.append(dict(x=m["x"], s=m["s"], v=m["v"], onset=int(m["onset"]), cond=r["cond"], str_db=float(r["str_db"])))
    return out


###########################################################
#                         SYSTEMS                         #
###########################################################

class Compact:
    def __init__(self, name):
        self.name = name
        self.c, self.fr, self.p, self.aux = cm.load(name)
        self._m = jax.jit(lambda x: cm.predict(self.c, self.fr, self.p, self.aux, x))
        self._e = jax.jit(lambda x, M: self.fr.enhance(x, M))

    def masks(self, xs, batch=10):
        return _batched(self._m, xs, batch, lambda n: self.fr.n_frames(n))

    def enhance(self, x, M):
        return np.asarray(self._e(jnp.asarray(x), jnp.asarray(M)))

    window, hop = property(lambda s: s.c.frame_len), property(lambda s: s.c.hop)


class Full:
    """The full model (stage 7 final H_28k) or the 8k original RNN, evaluated as trained (not retrained)."""

    def __init__(self, label, path):
        import frontend_gammatone as fe
        import model_variants as mv
        self.name, self.fe = label, fe
        self.model = mv.Trained.load(path)
        self.mv = mv
        self._e = jax.jit(lambda x, M: fe.enhance_with_mask(x, M))

    def masks(self, xs, batch=10):
        return self.mv.neural_masks(self.model, list(xs), batch=batch)

    def enhance(self, x, M):
        return np.asarray(self._e(jnp.asarray(x), jnp.asarray(M)))

    window, hop = 80, 40


def _batched(fn, xs, batch, nfr):
    xs = list(xs)
    order = np.argsort([len(x) for x in xs]); out = [None] * len(xs)
    for i in range(0, len(xs), batch):
        idx = order[i: i + batch]
        L = int(np.ceil(max(len(xs[j]) for j in idx) / 8000) * 8000)
        xb = np.zeros((batch, L), np.float32)
        for r, j in enumerate(idx):
            xb[r, : len(xs[j])] = xs[j]
        M = np.asarray(fn(jnp.asarray(xb)))
        for r, j in enumerate(idx):
            out[j] = M[r, : nfr(len(xs[j]))]
    return out


###########################################################
#                         METRICS                         #
###########################################################

def si_snr(ref, est):
    return off.si_snr(ref, est)


def xcorr_lag_ms(ref, est, max_lag=800):
    n = len(ref) + len(est)
    nf = 1 << int(np.ceil(np.log2(n)))
    c = np.fft.irfft(np.fft.rfft(est, nf) * np.conj(np.fft.rfft(ref, nf)), nf)
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    vals = np.concatenate([c[: max_lag + 1], c[-max_lag:]])
    return 1000.0 * lags[int(np.argmax(vals))] / FS


def dnsmos(y):
    return off.dnsmos(y)


def score_proxy(sys_, split="test", with_mos=True):
    x, s, v, snr = load_proxy(split)
    Ms = sys_.masks(x)
    rows, Y = [], []
    for i in range(len(x)):
        y = sys_.enhance(x[i], Ms[i]); Y.append(y.astype(np.float16))
        ed = sys_.enhance(x[i], np.ones_like(Ms[i]))                  # encode + decode only
        r = dict(system=sys_.name, clip=i, snr_db=float(snr[i]), si_snr=si_snr(s[i], y), si_snr_noisy=si_snr(s[i], x[i]),
                 si_snr_encdec=si_snr(s[i], ed), lag_ms=xcorr_lag_ms(s[i], y))
        if with_mos:
            r.update(zip(("ovrl", "sig", "bak"), dnsmos(y)))
        rows.append(r)
    np.savez_compressed(EV / f"enh_{split}_{sys_.name}.npz", y=np.stack(Y))
    return pd.DataFrame(rows)


def score_noisy(split="test"):
    x, s, v, snr = load_proxy(split)
    return pd.DataFrame([dict(system="noisy", clip=i, snr_db=float(snr[i]), si_snr=si_snr(s[i], x[i]),
                              si_snr_noisy=si_snr(s[i], x[i]), si_snr_encdec=np.nan, lag_ms=0.0,
                              **dict(zip(("ovrl", "sig", "bak"), dnsmos(x[i])))) for i in range(len(x))])


def score_transients(sys_, items):
    from pystoi import stoi
    import evaluate_metrics as em
    Ms = sys_.masks([it["x"] for it in items], batch=16)
    rows = []
    for it, M in zip(items, Ms):
        y = sys_.enhance(it["x"], M); sh = sys_.enhance(it["s"], M)
        rows.append(dict(system=sys_.name, cond=it["cond"], str_db=it["str_db"], si_snr=si_snr(it["s"], y),
                         si_snr_noisy=si_snr(it["s"], it["x"]), stoi=float(stoi(it["s"], y, FS)),
                         stoi_noisy=float(stoi(it["s"], it["x"], FS)),
                         peak_reduction_db=em.peak_level_reduction_db(it["x"], y, it["onset"]),
                         speech_change_db=20 * np.log10((np.sqrt(np.mean(sh ** 2)) + 1e-12) / (np.sqrt(np.mean(it["s"] ** 2)) + 1e-12))))
    return pd.DataFrame(rows)


###########################################################
#                     LATENCY / COMPUTE                   #
###########################################################

def encdec_ms_per_frame(window, hop, n_fft, n_bands, n=4000):
    """Wall-clock time to analyse one frame (window, FFT, band energies) and resynthesise it (gains, iFFT, OLA)."""
    rng = np.random.default_rng(0)
    win = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(window) / window)).astype(np.float32)
    G = rng.random((n_bands, n_fft // 2 + 1)).astype(np.float32); Gs = G / G.sum(0)
    buf = np.zeros(window, np.float32); ola = np.zeros(window, np.float32)
    M = np.ones(n_bands, np.float32)
    frames = rng.standard_normal((n, hop)).astype(np.float32)
    t0 = time.perf_counter()
    for f in frames:
        buf[:-hop] = buf[hop:]; buf[-hop:] = f
        X = np.fft.rfft(buf * win, n_fft)
        _E = (np.abs(X) ** 2) @ G.T
        y = np.fft.irfft(X * (M @ Gs), n_fft)[:window] * win
        ola[:-hop] = ola[hop:]; ola[-hop:] = 0; ola += y
    return 1000 * (time.perf_counter() - t0) / n


def ops_tree(fps, n_bands, lsn_list, U, W, K, readout, lstm, d_in, n_out, n_layers_rate):
    """Operation counts per second of audio for a belief-network denoiser.

    lsn_list: [(g, z)], rates via dbn_distributed (left child same rate, right child 3x slower).
    Rule: each sub-network's causal convolution runs at its INPUT frame rate (before pooling) = U*C_in*W MACs
    per input frame; attention (NNLS with 5 iterations, residual, gate) and the readout run at the sub-network's
    own rate; LSTMs, LayerNorm, stream selector and output layer run at every frame.
    NeuronOPS: one per unit state update (pooled CRBM units, coherence states, readout units, LSTM cells (h and c
    counted as one update per unit), output units)."""
    import dbn_distributed as dd
    syn, neu = 0.0, 0.0
    parts = {"belief_network": 0.0, "attention": 0.0, "readout": 0.0}
    for g, z in lsn_list:
        r_in = fps / (dd.rate_of(*dd.parent(g, z)) if g > 1 else 1)
        r_out = fps / dd.rate_of(g, z)
        c_in = n_bands if g == 1 else U
        conv = U * c_in * W * r_in
        attn = (2 * U * K + K + 5 * (K * K + K) + 6 * U) * r_out
        ro = 2 * U * readout * r_out
        parts["belief_network"] += conv; parts["attention"] += attn; parts["readout"] += ro
        syn += conv + attn + ro
        neu += (U * r_in) + (U * r_out) + readout * r_out
    s1, s2 = lstm
    l1 = 4 * s1 * (d_in + s1) * fps; l2 = 4 * s2 * (s1 + s2) * fps
    other = (s2 * n_out + s2 * len(lsn_list) + 2 * d_in) * fps
    parts.update(lstm1=l1, lstm2=l2, output_ln_selector=other)
    syn += l1 + l2 + other
    neu += (s1 + s2 + n_out) * fps
    return dict(synops=syn, neuronops=neu, proxy=syn + 10 * neu, parts=parts)


def compute_compact(name):
    import dbn_distributed as dd
    c, fr, p, aux = cm.load(name)
    L = dd.lsn_ids(c.dbn_layers)
    d_in = c.n_bands + len(L) * c.readout + 3 * len(L)
    fps = c.fs / c.hop
    o = ops_tree(fps, c.n_bands, L, c.dbn_units, c.dbn_width, c.k_speech + c.k_noise, c.readout, c.lstm, d_in, c.n_bands, None)
    n_params = sum(int(np.size(a)) for a in jax.tree_util.tree_leaves(p)) + \
        sum(int(np.size(a)) for a in jax.tree_util.tree_leaves(aux["dbn"])) + \
        sum(int(np.size(a)) for a in jax.tree_util.tree_leaves(aux["mem"])) + 2 * c.n_bands
    return dict(o, params=n_params, size_kb=4 * n_params / 1024, fps=fps, window=c.frame_len, hop=c.hop, n_fft=c.n_fft,
                n_bands=c.n_bands)


def compute_full():
    """Full model H as built (64 bands, 2.5 ms hop, 15 sub-networks of 48 units, width 12, LSTM 128/64)."""
    import dbn_distributed as dd
    from config import CFG
    L = dd.lsn_ids(4)
    d_in = 64 + 15 * 16 + 3 * 15
    o = ops_tree(400.0, 64, L, 48, 12, 4 + 2 + 2, 16, (128, 64), d_in, 64, None)
    import model_variants as mv
    m = mv.Trained.load(cm.CFG.out_dir / "stage1" / "H_28k" / "seed0" / "best.pkl")
    n = sum(int(np.size(a)) for a in jax.tree_util.tree_leaves(m.params)) + \
        sum(int(np.size(a)) for a in jax.tree_util.tree_leaves(m.aux["dbn"])) + \
        sum(int(np.size(a)) for a in jax.tree_util.tree_leaves(m.aux.get("W", {})))
    return dict(o, params=n, size_kb=4 * n / 1024, fps=400.0, window=80, hop=40, n_fft=128, n_bands=64)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "build":
        build_proxy("test"); build_proxy("val", n=40, seed=7)
        print("proxy sets built")
    elif what == "noisy":
        score_noisy("test").to_csv(EV / "proxy_test_noisy.csv", index=False)
    elif what == "full":
        items = transient_set()
        for label, path in (("full_H28k", cm.CFG.out_dir / "stage1" / "H_28k" / "seed0" / "best.pkl"),
                            ("orig_RNN_8k", cm.CFG.out_dir / "stage1" / "C_long" / "seed0" / "best.pkl")):
            s = Full(label, path)
            t0 = time.time()
            score_proxy(s, "val", with_mos=False).to_csv(EV / f"proxy_val_{label}.csv", index=False)
            score_proxy(s, "test").to_csv(EV / f"proxy_test_{label}.csv", index=False)
            score_transients(s, items).to_csv(EV / f"transient_{label}.csv", index=False)
            print(label, f"scored ({time.time() - t0:.0f} s)", flush=True)
    elif what == "compact":
        name = sys.argv[2]
        s = Compact(name)
        t0 = time.time()
        score_proxy(s, "val", with_mos=False).to_csv(EV / f"proxy_val_{name}.csv", index=False)
        score_proxy(s, "test").to_csv(EV / f"proxy_test_{name}.csv", index=False)
        score_transients(s, transient_set()).to_csv(EV / f"transient_{name}.csv", index=False)
        print(name, f"scored ({time.time() - t0:.0f} s)", flush=True)
