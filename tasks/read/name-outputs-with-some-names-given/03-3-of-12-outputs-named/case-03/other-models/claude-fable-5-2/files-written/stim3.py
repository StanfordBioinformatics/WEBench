
import numpy as np, sys
sys.path.insert(0, '/work')
import stim, stim2
_orig_ell = stim.ell_mask
_state = {'soft': 0.0}
def _ell(cx, cy, rx, ry, ang=0.0, soft=0.006, fluff=0.0, N=None):
    if fluff and _state['soft'] > 0:
        soft = max(soft, _state['soft'])
    return _orig_ell(cx, cy, rx, ry, ang, soft, fluff, N)
stim.ell_mask = _ell
def render(P, bg, seed, blur=2.0):
    _state['soft'] = P.get('edge_soft', 0.0)
    try:
        return stim2.render(P, bg, seed, blur=blur)
    finally:
        _state['soft'] = 0.0
def two_blob(outer, inner, r, bg, seed, cx=0.5, cy=0.55, rx=0.33, ry=0.30):
    rng = np.random.default_rng(seed)
    b = stim2.bg2(bg, rng)
    R = stim.R
    A = np.empty((R, R, 3)); A[:] = np.asarray(outer, float)
    m = _orig_ell(cx, cy, rx, ry)
    if r > 0:
        mi = _orig_ell(cx, cy, rx * r, ry * r, soft=0.015)
        A = A * (1 - mi[..., None]) + np.asarray(inner, float)[None, None, :] * mi[..., None]
    t = 1 + 0.025 * stim.nz(rng, 1.5) + 0.08 * stim.nz(rng, 18)
    A = np.clip(A * t[..., None], 0, 255)
    return stim.compose(b, [(A, m)], rng)
