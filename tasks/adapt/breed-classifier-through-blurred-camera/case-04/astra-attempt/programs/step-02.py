# WHY: Analyze weight-derived spatial spectra and kernel structure; no images or network evaluations.
import numpy as np
S = np.load("/work/source_weights.npz")
w = S["conv1_w"]
np.set_printoptions(precision=3, suppress=True, linewidth=150)
for k in range(32):
    a = w[k]
    print("filter", k, "bias", S["conv1_b"][k], "norm", np.linalg.norm(a),
          "RGB DC", a.sum((1,2)))
    print(a.sum(0))
for name in ["conv1_w","conv2_w","conv3_w"]:
    a = S[name]
    h, ww = a.shape[-2:]
    print(name, "spatial energy:")
    print(np.sum(a*a, axis=(0,1)))
    f = np.fft.fft2(a, s=(128,128), axes=(-2,-1))
    e = np.sum(abs(f)**2, axis=(0,1))
    freq = np.fft.fftfreq(128)
    r = np.maximum(abs(freq[:,None]),abs(freq[None,:]))
    print("Energy fractions below square cutoff (cycles/pixel)",
          [(x, float(e[r<=x].sum()/e.sum())) for x in [.05,.1,.15,.2,.25,.35]])
