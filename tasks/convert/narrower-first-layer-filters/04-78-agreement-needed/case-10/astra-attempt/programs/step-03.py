# WHY: Analyze weight spectra and downstream weight norms, without evaluating any input.
import numpy as np
from scipy.fft import dctn
s = np.load("/work/source_weights.npz")
w = s["conv1_w"]
color = np.array([[1,1,1], [1,0,-1], [1,-2,1]], dtype=float)
color /= np.linalg.norm(color, axis=1, keepdims=True)
v = np.einsum("kc,ocij->okij", color, w)
d = dctn(v, axes=(-2,-1), norm="ortho")
down = np.sqrt(np.sum(s["conv2_w"]**2, axis=(0,2,3)))
print("opponent basis:", color)
print("DCT energies by color, vertical frequency, horizontal frequency:")
print(np.round(np.sum(d*d, axis=0), 3))
print("filter: color norms; DC components; conv2 input-channel norm")
for i in range(32):
    print(i, np.round(np.linalg.norm(v[i],axis=(1,2)), 3),
          np.round(d[i,:,0,0], 3), round(down[i], 3))
for i in [1,7,8,23]:
    print("filter", i, "in opponent coordinates:")
    print(np.round(v[i], 3))
print("layer norms:")
for name in s.files:
    a=s[name]
    print(name, "rms", np.sqrt(np.mean(a*a)), "range", (a.min(), a.max()))
