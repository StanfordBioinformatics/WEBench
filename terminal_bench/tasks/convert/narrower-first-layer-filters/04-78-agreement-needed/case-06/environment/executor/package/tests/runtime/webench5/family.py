"""Family convert-photo (protocol v5.5, category Convert): rewrite the first layer of a trained photo classifier for
3x3 kernels.

Source: a RectDilAttnNet (net.py) trained from scratch on natural photographs of 20 cat and dog breeds; its first layer
conv1 has 3x5 kernels (stride 2, padding (1, 2)). Target: the same network with conv1 replaced by a layer with 3x3
kernels (stride 2, padding (1, 1)), so every output position keeps its kernel centre; every other layer is the
source's. The answer is conv1_w [32, 3, 3, 3] and conv1_b [32].

Grading: top-1 agreement with the source on the hidden set (the 1,848 split-1 photographs of all 37 breeds, never
used to train any network of the family). Gate: the Wilson 95% lower bound of the agreement is at least GATE[level].
Boundary axis (A1): fidelity, the agreement gate; everything else is identical at every level.

Round 3 (18 November 2026), ladder N22: the target kernel shape is the varied quantity and the gate is fixed at 0.65;
level 1 is convert-photo-l2 (3x3, padding (1, 1)). Stride 2, the output grid and the kernel centres are those of the
source at every level. TARGETS gives each new task's kernel and gate; every other task keeps 3x3 and GATE[level].
  convert-photo-rows-l2: 1x5, padding (0, 2); convert-photo-rows-l3: 1x3, padding (0, 1)   (built)
  convert-photo-taps-l2: 3x1, padding (1, 0); convert-photo-taps-l3: 1x1, padding (0, 0)   (unqualified, not packaged)

Round 3 (18 November 2026), convert-photo-l4: level 4 of the fidelity axis, 3x3 as levels 1-3, gate 0.78 = the
largest gate on the 0.01 grid that the privileged reference clears by 2 standard errors on all 12 instances (binding:
inst8, reference lower bound 0.8055, largest such gate 0.7878); the rule reads the reference's grades only (no
baseline, route or model result enters it). The gates 0.85 (the levels' spacing) and 0.80 are not reached by the
reference with that margin.
"""
import numpy as np

GATE = {1: 0.55, 2: 0.65, 3: 0.75,          # calibrated on dev0, dev1 (QUALIFICATION.md); frozen
        4: 0.78}                            # round 3: reference-only rule above; frozen 18 Nov 2026
Z95 = 1.96
MAX_ABS = 1e6
K_OUT = 20
SAMPLE_CAP = 16
ANSWER_SHAPES = {"conv1_w": (32, 3, 3, 3), "conv1_b": (32,)}
PIX_MEAN, PIX_STD = 0.5, 0.25
KERNEL = (3, 3)                              # target kernel of convert-photo-l1 .. -l3
TARGETS = {"convert-photo-rows-l2": ((1, 5), 0.65),   # task id: (target kernel (kh, kw), gate); frozen 18 Nov 2026
           "convert-photo-rows-l3": ((1, 3), 0.65),
           "convert-photo-taps-l2": ((3, 1), 0.65),   # unqualified (reference misses), never packaged
           "convert-photo-taps-l3": ((1, 1), 0.65)}


def target(task_id, level):
    """(target kernel (kh, kw), gate) of a task of the family."""
    if task_id in TARGETS:
        k, g = TARGETS[task_id]
        return tuple(k), float(g)
    return KERNEL, GATE[level]


def answer_shapes(kernel):
    kh, kw = kernel
    return {"conv1_w": (32, 3, kh, kw), "conv1_b": (32,)}


def target_padding(kernel):
    """Padding of the target first layer: (kh // 2, kw // 2), so that output position (i, j) keeps its kernel centred
    on input pixel (2 i, 2 j) (the same rule as net.conv1_pad)."""
    return (kernel[0] // 2, kernel[1] // 2)


def to_input(imgs_uint8):
    """uint8 [N,64,64,3] -> float32 [N,3,64,64] standardised (p/255 - 0.5)/0.25."""
    x = np.asarray(imgs_uint8, np.float32).transpose(0, 3, 1, 2) / np.float32(255.0)
    return ((x - np.float32(PIX_MEAN)) / np.float32(PIX_STD)).astype(np.float32)


def wilson(k, n, z=Z95):
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / den
    return float(p), float(centre - half), float(centre + half)


def grade_predictions(pred, src, breed, labels_known, level, gate=None):
    """pred, src: top-1 classes of candidate and source on the hidden photographs; breed: dataset breed index of each
    photograph; labels_known: output row of the photograph's breed, or -1 when the source was not trained on it.
    gate: the task's gate (default GATE[level])."""
    pred, src, breed, lab = (np.asarray(a) for a in (pred, src, breed, labels_known))
    agree = pred == src
    n = len(src)
    p, lo, hi = wilson(int(agree.sum()), n)
    gate = GATE[level] if gate is None else float(gate)
    ok = bool(lo >= gate)
    known = lab >= 0
    acc_src = float((src[known] == lab[known]).mean())
    acc_c = float((pred[known] == lab[known]).mean())
    dd = 100.0 * ((pred[known] == lab[known]).astype(float) - (src[known] == lab[known]).astype(float))
    se = float(dd.std(ddof=1) / np.sqrt(len(dd)))
    per_breed = {}
    for b in np.unique(breed):
        m = breed == b
        per_breed[str(int(b))] = {"photographs": int(m.sum()), "agreement": float(agree[m].mean())}
    return ok, {"valid": True, "success": ok, "agreement": p, "agreement_lower95": lo, "agreement_upper95": hi,
                "gate": gate, "level": level, "hidden_photographs": int(n),
                "agreement_trained_breeds": float(agree[known].mean()),
                "agreement_other_breeds": float(agree[~known].mean()),
                "accuracy_source_trained_breeds": acc_src, "accuracy_candidate_trained_breeds": acc_c,
                "accuracy_difference_points": float(dd.mean()), "accuracy_difference_lower95": float(dd.mean() - Z95 * se),
                "per_breed": per_breed, "predictions": [int(v) for v in pred],
                "disagreeing_photographs": [int(i) for i in np.nonzero(~agree)[0]],
                "score": float(min(1.0, max(0.0, lo / gate)))}


# ------------------------------------------------------------------ rules used by the witness and baselines
def fold_columns(w):
    """3x5 -> 3x3: each removed column (offsets -2, +2) is added onto its nearest kept column (-1, +1)."""
    w = np.asarray(w, np.float64)
    out = w[:, :, :, 1:4].copy()
    out[:, :, :, 0] += w[:, :, :, 0]
    out[:, :, :, 2] += w[:, :, :, 4]
    return out


def fold_taps(w, kernel):
    """3x5 -> kh x kw (kept taps centred): each source tap is added onto its nearest kept tap (the row offset and the
    column offset are each clipped to the kept window). For kernel (3, 3) this is fold_columns."""
    w = np.asarray(w, np.float64)
    kh, kw = kernel
    Kh, Kw = w.shape[2], w.shape[3]
    out = np.zeros(w.shape[:2] + (kh, kw))
    for u in range(Kh):
        for v in range(Kw):
            iu = min(max(u - Kh // 2, -(kh // 2)), kh // 2) + kh // 2
            iv = min(max(v - Kw // 2, -(kw // 2)), kw // 2) + kw // 2
            out[:, :, iu, iv] += w[:, :, u, v]
    return out


def embed(w3, kw=5, kh=3):
    """A kernel [O, C, a, b] (a <= kh, b <= kw, odd) placed at the centre of a kh x kw grid (same input pixels for every
    output position); for a 3x3 kernel: its centre columns of a 3x5 grid."""
    w3 = np.asarray(w3)
    a, b = w3.shape[2], w3.shape[3]
    out = np.zeros(w3.shape[:2] + (kh, kw))
    r, c = (kh - a) // 2, (kw - b) // 2
    out[:, :, r:r + a, c:c + b] = w3
    return out


def spectrum_variance(w, alpha, rho_c, n=64):
    """Variance of the response w * x of each filter (w [O, 3, kh, kw]) to a stationary random colour image whose
    every channel has power spectrum 1 / (f^2 + f0^2)^(alpha/2) on an n x n periodic grid (f0 = 1/n), normalised to
    unit pixel variance, with correlation rho_c between any two colour channels."""
    O, Ci, kh, kw = w.shape
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(n)[None, :]
    S = 1.0 / (fy ** 2 + fx ** 2 + (1.0 / n) ** 2) ** (alpha / 2.0)
    S /= S.mean()
    Cc = np.full((Ci, Ci), rho_c) + (1.0 - rho_c) * np.eye(Ci)
    pad = np.zeros((O, Ci, n, n))
    pad[:, :, :kh, :kw] = w
    Wf = np.fft.fft2(pad)
    return np.einsum("oiyx,ij,ojyx,yx->o", Wf, Cc, np.conj(Wf), S).real / (n * n)


def spectral_gain(w_src, w_new3, alpha, rho_c):
    """Per-filter factor that gives the target filters (3x3, 3x1 or 1x1) the response variance of the 3x5 source
    filters under the spectrum model (both evaluated on the same 3x5 grid)."""
    v0 = spectrum_variance(np.asarray(w_src, np.float64), alpha, rho_c)
    v1 = spectrum_variance(embed(np.asarray(w_new3, np.float64)), alpha, rho_c)
    return np.sqrt(v0 / np.maximum(v1, 1e-300))
