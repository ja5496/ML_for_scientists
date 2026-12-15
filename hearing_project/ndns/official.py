# Adapters around the N-DNS repository's own scoring code (imported as-is, never edited) - Jake Abraham
"""
PLAIN WORDS
-----------
Every N-DNS quality number in this folder comes from the challenge repository's own files:
  snr.py                          -> si_snr(target, estimate)       (needs torch)
  dnsmos.py                       -> DNSMOS(model_path=...)(audio)  (OVRL, SIG, BAK)
  audio_dataloader.py             -> DNSAudio(root)                 (Test Set 1 loader, when the data exists)
  example_metricsboard_writeout.py -> the metricsboard YAML schema (its keys are read from the file's source)
The repository is a fork of the community copy of Intel's archived repo, cloned over HTTPS into
hearing_project/external/IntelNeuromorphicDNSChallenge (no submodules; `bash ndns/setup_ndns.sh`).

DNSMOS needs Microsoft's P.835 model `sig_bak_ovr.onnx`, which normally comes from the microsoft_dns submodule
(not initialised here). We pass dnsmos.DNSMOS the copy of that same file bundled in the `speechmos` PyPI package
(sha256 below); the DNSMOS class, its polynomial fits and its 9.01-s windowing are the repo's, unchanged.
"""
import ast
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("NDNS_REPO", HERE.parent / "external" / "IntelNeuromorphicDNSChallenge")).resolve()
if not (REPO / "snr.py").exists():
    raise FileNotFoundError(f"N-DNS repo not found at {REPO}: run `bash ndns/setup_ndns.sh` or set NDNS_REPO")
sys.path.append(str(REPO))

import snr as _snr            # noqa: E402  (repo file)
import dnsmos as _dnsmos      # noqa: E402  (repo file)


def _onnx_path():
    own = REPO / "microsoft_dns" / "DNSMOS" / "DNSMOS" / "sig_bak_ovr.onnx"
    if own.exists():
        return own
    import speechmos
    return Path(speechmos.__file__).parent / "dnsmos_models" / "sig_bak_ovr.onnx"


ONNX = _onnx_path()
ONNX_SHA256 = hashlib.sha256(ONNX.read_bytes()).hexdigest()
_MOS = None


def si_snr(target, estimate):
    """Repo's snr.si_snr on 1-D or batched arrays; returns float or np.ndarray."""
    r = _snr.si_snr(np.asarray(target, np.float32), np.asarray(estimate, np.float32)).numpy()
    return float(r) if r.ndim == 0 else r


def dnsmos(audio):
    """Repo's DNSMOS: returns (OVRL, SIG, BAK) for one clip."""
    global _MOS
    if _MOS is None:
        _MOS = _dnsmos.DNSMOS(model_path=os.path.relpath(ONNX, Path(_dnsmos.__file__).parent),
                              providers=["CPUExecutionProvider"])
    o, s, b = _MOS(np.asarray(audio, np.float64))
    return float(o), float(s), float(b)


def dns_audio(root):
    """Repo's Test Set 1 / validation loader."""
    import audio_dataloader
    return audio_dataloader.DNSAudio(root=str(root).rstrip("/") + "/")


def metricsboard_keys():
    """Key order of an entry in the repo's example_metricsboard_writeout.py (parsed, not executed)."""
    tree = ast.parse((REPO / "example_metricsboard_writeout.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict) and node.keys and all(isinstance(k, ast.Constant) for k in node.keys):
            return [k.value for k in node.keys]
    raise RuntimeError("no entry dict found in example_metricsboard_writeout.py")


def write_metricsboard(entries, path):
    """Same schema and yaml.dump call as the repo's example writer."""
    import yaml
    keys = metricsboard_keys()
    bad = [set(e) ^ set(keys) for e in entries if set(e) != set(keys)]
    if bad:
        raise ValueError(f"metricsboard entries do not match the repo schema: {bad[0]}")
    with open(path, "w") as f:
        yaml.dump([{k: e[k] for k in keys} for e in entries], f)
