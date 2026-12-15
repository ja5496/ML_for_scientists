# Causality and alignment checks for a compact configuration (brief step 3) - Jake Abraham
"""
1. Causality: change the input after sample n; every mask frame whose analysis window ends before n must be
   bit-identical (no output frame may use input beyond the current window).
2. Alignment: with the mask fixed at 1, encode + decode returns the input sample for sample (max abs error,
   SI-SNR of the round trip) and the cross-correlation lag is 0.
Usage: python ndns/check_causal.py S1
"""
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import compact as cm                     # noqa: E402
import evaluate as ev                    # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "S1"
c, fr, p, aux = cm.load(name)
x, s, v, _ = ev.load_proxy("val")
x0 = jnp.asarray(x[:2, :48000])
n = 30000
x1 = x0.at[:, n:].set(jnp.asarray(np.random.default_rng(0).standard_normal((2, 48000 - n)), jnp.float32))
M0, M1 = (np.asarray(cm.predict(c, fr, p, aux, a)) for a in (x0, x1))
# frame j covers samples [hop*j - (window - hop), hop*j + hop - 1]
last_safe = (n - c.hop) // c.hop                       # frames ending at or before sample n - 1
diff_before = np.abs(M0[:, : last_safe + 1] - M1[:, : last_safe + 1]).max()
diff_after = np.abs(M0[:, last_safe + 1:] - M1[:, last_safe + 1:]).max()
y = np.asarray(fr.enhance(jnp.asarray(x[:4]), jnp.ones((4, fr.n_frames(x.shape[1]), c.n_bands))))
err = np.abs(y - x[:4]).max()
rt = np.mean([ev.si_snr(x[i], y[i]) for i in range(4)])
lag = [ev.xcorr_lag_ms(x[i], y[i]) for i in range(4)]
out = (f"{name}: causality: max mask change before the edit {diff_before:.2e} (must be 0), after {diff_after:.2e}\n"
       f"{name}: encode+decode with mask = 1: max abs error {err:.2e}, round-trip SI-SNR {rt:.1f} dB, lag {lag} ms")
print(out)
(cm.OUT / name / "checks.txt").write_text(out + "\n")
