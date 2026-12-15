# Compact transient-reduction model for the Intel N-DNS Track 1 comparison - Jake Abraham
"""
PLAIN WORDS
-----------
A scaled-down copy of the proposed model (gammatone "ear" -> belief network + attention -> LSTM ->
ideal-ratio-mask gains -> resynthesis), sized so its computation per second of audio is close to the
N-DNS SDNN baseline. The architecture is unchanged; only the scaling levers named in the brief move:
fewer gammatone channels (32), a longer hop (4 ms, 8 ms window), a smaller belief network (2 layers =
3 sub-networks, 16 units each), smaller LSTMs (64 / 32), and a smaller readout. It is trained on speech
in general background noise (not just transients), with an IRM loss plus an SI-SNR loss on the
resynthesised waveform, because N-DNS ranks on SI-SNR.

N-DNS split:  encoder = gammatone analysis (no learned weights)
              denoiser = belief network + attention + LSTMs + output layer (every learned weight)
              decoder = mask -> per-bin gains -> overlap-add resynthesis (no learned weights)

Reuses the full model's building blocks unchanged (dbn_crbm, attention_feedback, mask_estimator_lstm,
local_memory.nmf); none of the full model's files are modified.
"""
import json
import math
import pickle
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import attention_feedback as af          # noqa: E402
import dbn_crbm                          # noqa: E402
import dbn_distributed as dd             # noqa: E402
import local_memory as lm                # noqa: E402
import mask_estimator_lstm as ml         # noqa: E402
from config import CFG                   # noqa: E402
from optim import adam_init, adam_update, clip_by_global_norm, make_schedule  # noqa: E402

CACHE = CFG.data.cache_dir
OUT = HERE.parent / "runs" / "ndns"


@dataclass(frozen=True)
class Cfg:
    name: str = "S1"
    fs: int = 16_000
    frame_len: int = 128            # 8 ms window -> data buffer latency
    hop: int = 64                   # 4 ms hop -> 250 frames / s
    n_fft: int = 128
    n_bands: int = 32
    fmin: float = 50.0
    fmax: float = 8_000.0
    dbn_layers: int = 2             # 1 + 2 = 3 sub-networks
    dbn_units: int = 16
    dbn_width: int = 6              # 6 x 4 ms = 24 ms bases
    readout: int = 8
    lstm: tuple = (64, 32)
    k_speech: int = 4
    k_noise: int = 4
    sisnr_weight: float = 1e-3      # loss = MSE(mask, IRM) - w * SI-SNR(dB)

    @property
    def hop_ms(self):
        return 1000.0 * self.hop / self.fs


###########################################################
#                 ENCODER / DECODER (no weights)          #
###########################################################

class Front:
    """Gammatone-weighted STFT analysis and overlap-add synthesis (same method as frontend_gammatone.py, sized by cfg)."""

    def __init__(self, c: Cfg):
        assert c.frame_len == 2 * c.hop
        self.c = c
        nb = c.n_fft // 2 + 1
        e = lambda f: 21.4 * np.log10(4.37e-3 * f + 1.0)
        ei = lambda v: (10 ** (v / 21.4) - 1.0) / 4.37e-3
        fc = ei(np.linspace(e(c.fmin), e(c.fmax), c.n_bands))
        f = np.arange(nb) * c.fs / c.n_fft
        bw = 1.019 * 24.7 * (4.37e-3 * fc + 1.0)
        G = (1.0 + ((f[None, :] - fc[:, None]) / bw[:, None]) ** 2) ** -4
        self.G = jnp.asarray(G, jnp.float32)
        self.Gs = jnp.asarray(G / G.sum(0, keepdims=True), jnp.float32)
        n = c.frame_len
        self.win = jnp.sqrt(0.5 - 0.5 * jnp.cos(2 * jnp.pi * jnp.arange(n) / n)).astype(jnp.float32)

    def n_frames(self, N):
        c = self.c
        padded = c.frame_len - c.hop + N
        padded = int(math.ceil(padded / c.hop)) * c.hop + c.hop
        return (padded - c.frame_len) // c.hop + 1

    def stft(self, x):
        c = self.c
        N = x.shape[-1]; T = self.n_frames(N)
        total = (T - 1) * c.hop + c.frame_len
        left = c.frame_len - c.hop
        xp = jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(left, total - left - N)])
        idx = jnp.arange(T)[:, None] * c.hop + jnp.arange(c.frame_len)[None, :]
        return jnp.fft.rfft(xp[..., idx] * self.win, n=c.n_fft, axis=-1)

    def istft(self, Y, N):
        c = self.c
        fr = jnp.fft.irfft(Y, n=c.n_fft, axis=-1)[..., : c.frame_len] * self.win
        a, b = fr[..., : c.hop], fr[..., c.hop:]
        z = jnp.zeros_like(a[..., :1, :])
        y = (jnp.concatenate([a, z], -2) + jnp.concatenate([z, b], -2)).reshape(*fr.shape[:-2], -1)
        left = c.frame_len - c.hop
        return y[..., left: left + N]

    def energies(self, X):
        return (jnp.abs(X) ** 2) @ self.G.T

    def irm(self, s, v):
        S2, V2 = self.energies(self.stft(s)), self.energies(self.stft(v))
        return jnp.sqrt(S2 / (S2 + V2 + 1e-12))

    def enhance(self, x, M):
        return self.istft(self.stft(x) * (M @ self.Gs), x.shape[-1])


###########################################################
#                     DATA (local proxy)                  #
###########################################################

def load_clips(name):
    z = np.load(CACHE / f"{name}.npz", allow_pickle=True)
    a, o = z["audio"], z["offsets"]
    return [a[o[i]: o[i + 1]] for i in range(len(o) - 1)]


def noise_split(split):
    """FSD50K non-transient sound clips (already excluded speech / music labels), split by clip index."""
    clips = load_clips("pretrain_sounds")
    sel = {"test": lambda i: i % 10 == 0, "val": lambda i: i % 10 == 1, "train": lambda i: i % 10 >= 2}[split]
    return [c for i, c in enumerate(clips) if sel(i) and np.sqrt(np.mean(c ** 2)) > 1e-4]


def _crop_loop(rng, clip, L):
    if len(clip) < L:
        clip = np.tile(clip, int(np.ceil(L / len(clip))) + 1)
    o = rng.integers(0, len(clip) - L + 1)
    return clip[o: o + L]


def mix(rng, s, v, snr_db, level_db):
    s = s / (np.sqrt(np.mean(s ** 2)) + 1e-9) * 10 ** (level_db / 20)
    v = v / (np.sqrt(np.mean(v ** 2)) + 1e-9) * np.sqrt(np.mean(s ** 2)) * 10 ** (-snr_db / 20)
    x = s + v
    pk = np.abs(x).max()
    if pk > 0.99:
        s, v, x = s * 0.99 / pk, v * 0.99 / pk, x * 0.99 / pk
    return x.astype(np.float32), s.astype(np.float32), v.astype(np.float32)


def q16(a):
    """16-bit PCM grid, as in the N-DNS synthesizer's WAV output."""
    return (np.clip(np.round(a * 32768.0), -32768, 32767) / 32768.0).astype(np.float32)


class Batches:
    """Online mixtures as in N-DNS synthesis: SNR U(-5, 20) dB, speech level U(-35, -15) dBFS.

    transient_p > 0: with that probability a clip from our transient corpus (same split) is added on top of the
    background noise at STR U(-15, 0) dB (peak-window RMS rule from data_mixing). q16: quantise to 16-bit PCM."""

    def __init__(self, split, seed, B=16, L=32_000, transient_p=0.0, q16=False):
        self.sp = [c for c in load_clips(f"speech_{split}") if len(c) > 8000]
        self.no = noise_split(split)
        self.rng = np.random.default_rng(seed)
        self.B, self.L, self.tp, self.q = B, L, transient_p, q16
        if transient_p > 0:
            import data_mixing as dm
            self.dm = dm
            self.tr = dm.load_corpus().transients[split]

    def _one(self, r):
        x, s, v = mix(r, _crop_loop(r, self.sp[r.integers(len(self.sp))], self.L),
                      _crop_loop(r, self.no[r.integers(len(self.no))], self.L),
                      r.uniform(-5, 20), r.uniform(-35, -15))
        if self.tp > 0 and r.uniform() < self.tp:
            t = np.asarray(self.tr.clip(r.integers(len(self.tr))), np.float32)[: self.L // 2]
            t = self.dm.str_scale(s, t, r.uniform(-15, 0))
            o = r.integers(0, self.L - len(t) + 1)
            v = v.copy(); v[o: o + len(t)] += t
            x = s + v
            pk = np.abs(x).max()
            if pk > 0.99:
                s, v, x = s * 0.99 / pk, v * 0.99 / pk, x * 0.99 / pk
        if self.q:
            s, v = q16(s), q16(v)
            x = q16(s + v)
        return x.astype(np.float32), s.astype(np.float32), v.astype(np.float32)

    def __next__(self):
        out = [self._one(self.rng) for _ in range(self.B)]
        return {k: np.stack([o[i] for o in out]) for i, k in enumerate("xsv")}


###########################################################
#                   DENOISER (learned)                    #
###########################################################

def lsns(c):
    return dd.lsn_ids(c.dbn_layers)


def feats(fr, x, stats):
    """(B, N) -> z-scored log band energies (B, T, nb)."""
    L = jnp.log(fr.energies(fr.stft(x)) + 1e-8)
    return (L - stats["mean"]) / stats["std"]


def dbn_forward(c, dbn, F0, mem=None, attn_kw=None):
    """F0 (B, nb, T) -> {lsn: dict(F, F_att, F_rej, bel)} at each sub-network's own rate. Causal."""
    out = {}
    for g, z in lsns(c):
        if (g, z) not in dbn:                                   # layer-wise pretraining: only trained ones run
            continue
        v = F0 if g == 1 else out[dd.parent(g, z)]["F_att"]
        F = dbn_crbm.encode(dbn[(g, z)], v, dd.pool_of(g, z))
        if mem is not None:
            Fa, Fr, bel = af.apply(F, (mem[(g, z)], c.k_speech, c.k_noise), c.hop_ms * dd.rate_of(g, z), **(attn_kw or {}))
        else:
            Fa, Fr, bel = F, None, None
        out[(g, z)] = dict(F=F, F_att=Fa, F_rej=Fr, bel=bel)
    return out


def predict(c, fr, params, aux, x):
    """Waveform (B, N) -> masks (B, T, nb)."""
    fb = feats(fr, x, aux["stats"])
    T = fb.shape[1]
    out = dbn_forward(c, aux["dbn"], jnp.swapaxes(fb, 1, 2), aux["mem"])
    hold = lambda a, l: dd.hold_to_base(a, dd.rate_of(*l), T)
    L = lsns(c)
    Z = jnp.stack([jnp.concatenate([hold(out[l]["F_att"], l), hold(out[l]["F_rej"], l)], 1) for l in L], 1)
    Z = jnp.transpose(Z, (0, 3, 1, 2))                                          # (B, T, L, 2U)
    bel = jnp.stack([hold(out[l]["bel"], l) for l in L], 1)                    # (B, L, 3, T)
    bel = jnp.transpose(jnp.concatenate([jnp.log1p(bel[:, :, :2]), bel[:, :, 2:]], 2), (0, 3, 1, 2))
    return ml.run_dbn_stream(params, fb, Z, bel)[0]


def init_net(key, c):
    L, C, r = len(lsns(c)), 2 * c.dbn_units, c.readout
    d_in = c.n_bands + L * r + 3 * L
    k1, k2, k3 = jax.random.split(key, 3)
    p = ml.init_mask_net(k1, d_in, c.lstm, c.n_bands)
    lim = jnp.sqrt(6.0 / (C + r))
    p["readout"] = {"W": jax.random.uniform(k2, (L, C, r), minval=-lim, maxval=lim), "b": jnp.zeros((L, r))}
    p["selector"] = {"W": 0.01 * jax.random.normal(k3, (c.lstm[1], L)), "b": jnp.zeros(L)}
    p["ln"] = {"g": jnp.ones(d_in), "b": jnp.zeros(d_in)}
    return p


def si_snr(ref, est, eps=1e-8):
    """N-DNS definition (zero-mean, scale-invariant). (..., N) -> (...) in dB."""
    ref = ref - ref.mean(-1, keepdims=True); est = est - est.mean(-1, keepdims=True)
    s_t = (jnp.sum(est * ref, -1, keepdims=True) / (jnp.sum(ref ** 2, -1, keepdims=True) + eps)) * ref
    e = est - s_t
    return 10 * jnp.log10(jnp.sum(s_t ** 2, -1) / (jnp.sum(e ** 2, -1) + eps) + eps)


###########################################################
#          STAGE A: belief network + memories             #
###########################################################

def pretrain_dbn(c, fr, stats, steps=600, B=16, seed=0, log=print):
    rng_key = jax.random.PRNGKey(seed)
    data = Batches("train", seed + 7, B=B)
    dbn = {}
    for (g, z) in lsns(c):
        c_in = c.n_bands if g == 1 else c.dbn_units
        rng_key, k = jax.random.split(rng_key)
        p = dbn_crbm.init_crbm(k, c_in, c.dbn_units, c.dbn_width)
        vtype, pool = dd.visible_type(g, z), dd.pool_of(g, z)

        def get_v(x, dbn=dict(dbn), g=g, z=z):
            F0 = jnp.swapaxes(feats(fr, x, stats), 1, 2)
            if g == 1:
                return F0
            return dbn_forward(c, dbn, F0)[dd.parent(g, z)]["F_att"]

        @jax.jit
        def step(p, opt, x, key):
            v = jax.lax.stop_gradient(get_v(x))
            (l, m), gr = jax.value_and_grad(dbn_crbm.cd_loss, has_aux=True)(p, v, key, vtype, pool)
            p, opt = adam_update(p, gr, opt, lambda t: 1e-3)
            return p, opt, m
        opt = adam_init(p)
        t0 = time.time()
        for i in range(steps):
            rng_key, k = jax.random.split(rng_key)
            p, opt, m = step(p, opt, jnp.asarray(next(data)["x"]), k)
        log(f"  DBN LSN{g}{z}: {steps} CD-1 steps, recon {float(m['recon_mse']):.3f}, mean act {float(m['mean_act']):.3f} "
            f"({time.time() - t0:.0f} s)")
        dbn[(g, z)] = p
    return dbn


def build_memories(c, fr, stats, dbn, n=200, seed=1):
    """NMF memories per sub-network: speech (active frames of clean speech) and noise (noise-only crops)."""
    rng = np.random.default_rng(seed)
    sp = [c_ for c_ in load_clips("speech_train") if len(c_) > 8000]
    no = noise_split("train")
    xs = np.stack([mix(rng, _crop_loop(rng, sp[rng.integers(len(sp))], 32000), np.zeros(32000), 0, -25)[1] for _ in range(n)])
    xn = np.stack([_crop_loop(rng, no[rng.integers(len(no))], 32000) for _ in range(n)]).astype(np.float32)
    xn = xn / (np.sqrt(np.mean(xn ** 2, 1, keepdims=True)) + 1e-9) * 10 ** (-25 / 20)
    fwd = jax.jit(lambda x: {l: o["F"] for l, o in dbn_forward(c, dbn, jnp.swapaxes(feats(fr, x, stats), 1, 2)).items()})
    E = lambda x: fr.energies(fr.stft(jnp.asarray(x))).sum(-1)                 # (B, T) frame energy

    def collect(x, active_only):
        acc = {l: [] for l in lsns(c)}
        for i in range(0, len(x), 25):
            xb = x[i: i + 25]
            o = fwd(jnp.asarray(xb))
            e = np.asarray(E(xb)); db = 10 * np.log10(e + 1e-12)
            keep_base = db > (db.max(1, keepdims=True) - 40) if active_only else np.ones_like(db, bool)
            for l, F in o.items():
                R = dd.rate_of(*l); Tn = F.shape[-1]
                keep = keep_base[:, : Tn * R].reshape(keep_base.shape[0], Tn, R).any(-1)
                acc[l].append(np.asarray(F).transpose(1, 0, 2)[:, keep])
        return {l: np.concatenate(v, 1) for l, v in acc.items()}
    As, An = collect(xs, True), collect(xn, False)
    return {l: jnp.asarray(np.concatenate([lm.nmf(As[l], c.k_speech), lm.nmf(An[l], c.k_noise)], 1)) for l in lsns(c)}


###########################################################
#                STAGE B: mask network training           #
###########################################################

def train(c: Cfg, minutes=60.0, max_steps=20_000, B=16, lr=1e-3, seed=0, val_every=200, log=print,
          init=None, transient_p=0.0, q16=False, cosine=False, warmup=0):
    out = OUT / c.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "cfg.json").write_text(json.dumps(asdict(c), indent=1))
    fr = Front(c)
    tr = Batches("train", seed, B=B, transient_p=transient_p, q16=q16)
    L0 = np.concatenate([np.asarray(jnp.log(fr.energies(fr.stft(jnp.asarray(next(tr)["x"]))) + 1e-8)).reshape(-1, c.n_bands)
                         for _ in range(16)])
    stats = {"mean": jnp.asarray(L0.mean(0)), "std": jnp.asarray(L0.std(0) + 1e-5)}
    t0 = time.time()
    if init:                                                                   # warm start: weights + belief net + memories
        d = pickle.load(open(init, "rb"))
        aux, params = d["aux"], d["params"]
        (out / "init.txt").write_text(f"warm start from {init}\n")
        log(f"  warm start from {init}")
    else:
        dbn = pretrain_dbn(c, fr, stats, seed=seed, log=log)
        mem = build_memories(c, fr, stats, dbn)
        log(f"  belief network + memories ready ({time.time() - t0:.0f} s)")
        aux = {"stats": stats, "dbn": dbn, "mem": mem}
        params = init_net(jax.random.PRNGKey(seed + 1), c)
    json.dump(dict(transient_p=transient_p, q16=q16, init=str(init), lr=lr, B=B, seed=seed, minutes=minutes,
                   max_steps=max_steps, cosine=cosine, warmup=warmup),
              open(out / "train_args.json", "w"), indent=1)
    va = Batches("val", 999, B=32, L=64_000)
    vb = [next(va) for _ in range(2)]                                          # 64 fixed 4-s validation mixtures

    def loss_fn(p, x, s, v):
        M = predict(c, fr, p, aux, x)
        mse = jnp.mean((M - fr.irm(s, v)) ** 2)
        sis = jnp.mean(si_snr(s, fr.enhance(x, M)))
        return mse - c.sisnr_weight * sis, (mse, sis)
    sched = make_schedule(lr, max_steps, warmup=warmup, cosine=cosine)

    @jax.jit
    def step(p, opt, x, s, v):
        (l, (mse, sis)), g = jax.value_and_grad(loss_fn, has_aux=True)(p, x, s, v)
        g, gn = clip_by_global_norm(g, 1.0)
        p, opt = adam_update(p, g, opt, sched)
        return p, opt, l, mse, sis
    vloss = jax.jit(loss_fn)

    def val(p):
        r = [vloss(p, *(jnp.asarray(b[k]) for k in "xsv")) for b in vb]
        return float(np.mean([float(a[0]) for a in r])), float(np.mean([float(a[1][1]) for a in r]))
    opt = adam_init(params)
    best, hist, t1 = val(params)[0], [], time.time()
    pickle.dump({"cfg": asdict(c), "params": params, "aux": aux}, open(out / "best.pkl", "wb"))
    run = []
    for i in range(1, max_steps + 1):
        b = next(tr)
        params, opt, l, mse, sis = step(params, opt, *(jnp.asarray(b[k]) for k in "xsv"))
        run.append((float(l), float(mse), float(sis)))
        if i % val_every == 0:
            vl, vs = val(params)
            star = vl < best
            if star:
                best = vl
                pickle.dump({"cfg": asdict(c), "params": params, "aux": aux}, open(out / "best.pkl", "wb"))
            m = np.mean(run, 0); run = []
            hist.append(dict(step=i, train_loss=m[0], train_mse=m[1], train_sisnr=m[2], val_loss=vl, val_sisnr=vs,
                             minutes=(time.time() - t1) / 60))
            log(f"  step {i:5d}  train mse {m[1]:.4f} si-snr {m[2]:5.2f}  val loss {vl:.4f} si-snr {vs:5.2f}"
                f"{'  *' if star else ''}  ({(time.time() - t1) / 60:.1f} min)")
            json.dump(hist, open(out / "history.json", "w"), indent=0)
            if (time.time() - t1) / 60 > minutes:
                break
    (out / "done").write_text("ok")
    return out


def load(name):
    d = pickle.load(open(OUT / name / "best.pkl", "rb"))
    c = Cfg(**{k: tuple(v) if isinstance(v, list) else v for k, v in d["cfg"].items()})
    return c, Front(c), d["params"], d["aux"]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="S1")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--bands", type=int, default=32)
    ap.add_argument("--hop", type=int, default=64)
    ap.add_argument("--lstm", type=int, nargs=2, default=(64, 32))
    ap.add_argument("--units", type=int, default=16)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--init", default=None, help="warm start from this best.pkl (same configuration)")
    ap.add_argument("--transients", type=float, default=0.0, help="probability of adding a transient clip")
    ap.add_argument("--q16", action="store_true", help="16-bit PCM mixtures")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-steps", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0, help="training-data stream seed (use a new one when continuing a run)")
    ap.add_argument("--cosine", action="store_true", help="learning rate decays to 0 over --max-steps (cosine)")
    ap.add_argument("--warmup", type=int, default=0, help="linear learning-rate warm-up steps")
    a = ap.parse_args()
    c = Cfg(name=a.name, n_bands=a.bands, hop=a.hop, frame_len=2 * a.hop, n_fft=max(128, 2 * a.hop), lstm=tuple(a.lstm),
            dbn_units=a.units, dbn_layers=a.layers)
    if a.smoke:
        import functools
        pretrain_dbn = functools.partial(pretrain_dbn, steps=5)  # noqa: F811
        globals()["pretrain_dbn"] = pretrain_dbn
        train(c, minutes=0.5, max_steps=10, B=4, val_every=5, init=a.init, transient_p=a.transients, q16=a.q16)
    else:
        train(c, minutes=a.minutes, max_steps=a.max_steps, lr=a.lr, seed=a.seed, init=a.init, transient_p=a.transients,
              q16=a.q16, cosine=a.cosine, warmup=a.warmup)
