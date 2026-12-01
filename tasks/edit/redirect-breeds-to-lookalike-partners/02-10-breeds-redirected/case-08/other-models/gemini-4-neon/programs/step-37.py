# WHY: Generate 8 fresh held-out probe images (/work/probe4.npy) for end-to-end EXECUTE verification of /work/answer.npz vs source, and verify /work/answer.npz against Passes 1-3 LSE outputs.
import numpy as np

rng = np.random.default_rng(9999)
yy, xx = np.mgrid[-1:1:64j, -1:1:64j]

def make_pink(rng, alpha=1.5, mean_rgb=(0,0,0), std_rgb=0.7, cc=0.75):
    fy = np.fft.fftfreq(64)[:, None]; fx = np.fft.fftfreq(64)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    amp = 1.0 / np.maximum(f, 1.0/64.0)**alpha; amp[0, 0] = 0.0
    X = np.stack([np.fft.ifft2(amp * np.exp(1j * rng.uniform(0, 2*np.pi, (64,64)))).real for _ in range(3)])
    X = (X - X.mean(axis=(1,2), keepdims=True)) / (X.std(axis=(1,2), keepdims=True) + 1e-8)
    L = np.linalg.cholesky([[1, cc, cc*0.85], [cc, 1, cc], [cc*0.85, cc, 1]])
    X = np.tensordot(L, X, axes=([1], [0])) * std_rgb + np.array(mean_rgb)[:, None, None]
    return np.clip(X, -2.0, 2.0)

imgs4 = []
specs4 = [
    ((-1.3,-1.3,-1.3), ( 0.6, 0.5, 0.4), "pointy", False),
    (( 1.2, 1.1, 1.0), (-0.4,-0.2,-0.5), "pointy", True),
    (( 0.6, 0.2,-0.4), (-0.1, 0.4,-0.4), "floppy", False),
    (( 0.9, 0.9, 0.8), (-0.9,-0.9,-0.9), "floppy", False),
    ((-0.3,-0.3,-0.2), ( 0.4, 0.3, 0.1), "pointy", True),
    (( 0.7, 0.3,-0.3), (-0.3,-0.3,-0.3), "pointy", True),
    ((-1.2,-1.2,-1.2), ( 0.3,-0.1,-0.5), "floppy", True),
    (( 0.4, 0.1,-0.3), ( 0.5, 0.5, 0.4), "floppy", True),
]
for coat, bg, ear, fluffy in specs4:
    img = make_pink(rng, 1.7, bg, 0.45, 0.75)
    tex = make_pink(rng, 1.2 if fluffy else 1.6, coat, 0.32, 0.8)
    head = ((xx / 0.40)**2 + ((yy + 0.05) / 0.38)**2) < 1.0
    body = ((xx / 0.52)**2 + ((yy - 0.52) / 0.52)**2) < 1.0
    if ear == "pointy":
        e1 = (yy < -0.15) & (yy > -0.55) & (np.abs(xx + 0.24) < 0.15 * (yy + 0.58) / 0.43)
        e2 = (yy < -0.15) & (yy > -0.55) & (np.abs(xx - 0.24) < 0.15 * (yy + 0.58) / 0.43)
    else:
        e1 = (((xx + 0.35) / 0.14)**2 + ((yy - 0.06) / 0.28)**2) < 1.0
        e2 = (((xx - 0.35) / 0.14)**2 + ((yy - 0.06) / 0.28)**2) < 1.0
    mask = head | body | e1 | e2
    img[:, mask] = tex[:, mask]
    eye1 = ((xx + 0.14)**2 + (yy + 0.12)**2) < 0.045**2
    eye2 = ((xx - 0.14)**2 + (yy + 0.12)**2) < 0.045**2
    nose = ((xx)**2 + (yy - 0.03)**2) < 0.055**2
    img[:, eye1 | eye2 | nose] = -1.6
    imgs4.append(np.clip(img, -2.0, 2.0))

np.save("/work/probe4.npy", np.stack([im.reshape(-1) for im in imgs4], axis=0).astype(np.float64))

# Also evaluate saved /work/answer.npz on Passes 1-3 (47 images) for final logging
ans = np.load("/work/answer.npz")
nw, nb = ans["new_fc2_w"], ans["new_fc2_b"]
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]

p1, p2, p3 = np.load("/work/pass_1.npz"), np.load("/work/pass_2.npz"), np.load("/work/pass_3.npz")
h_all = np.vstack([p1["source__fc1"][1:], p2["source__fc1"], p3["source__fc1"]])
z_all = np.vstack([p1["source__outputs"][1:], p2["source__outputs"], p3["source__outputs"]])

out = h_all @ nw.T + nb[None, :]
preds = np.argmax(out, axis=1)
assert all(p in set(dst) for p in preds), "Redirected unit was predicted!"
lse = np.column_stack([np.logaddexp(z_all[:, s], z_all[:, t]) for s, t in redirect])
lse_dst_pred = dst[np.argmax(lse, axis=1)]
out_dst = out[:, dst]
out_dst_c = out_dst - out_dst.mean(1, keepdims=True)
lse_c = lse - lse.mean(1, keepdims=True)
lse_p = np.exp(lse - lse.max(1, keepdims=True)); lse_p /= lse_p.sum(1, keepdims=True)
lgs = out_dst_c * (lse_c.std() / out_dst_c.std()); lgs -= lgs.max(1, keepdims=True)
q = np.exp(lgs); q /= q.sum(1, keepdims=True)
kl = np.mean(np.sum(lse_p * np.log((lse_p + 1e-15) / (q + 1e-15)), axis=1))
print(f"Saved /work/answer.npz on Passes 1-3 (47 imgs): 0 redirected preds | AgLSE={100*np.mean(preds==lse_dst_pred):.1f}% | LogCor={np.corrcoef(out_dst_c.ravel(), lse_c.ravel())[0,1]:+.4f} | KL={kl:.4f}")
print(f"Active target logit range on Passes 1-3: [{out[:, dst].min():.2f}, {out[:, dst].max():.2f}], suppressed src logit range: [{out[:, src].min():.2f}, {out[:, src].max():.2f}]")
