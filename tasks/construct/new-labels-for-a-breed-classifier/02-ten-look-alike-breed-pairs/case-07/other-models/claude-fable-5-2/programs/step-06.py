# WHY: Inspect pass 1 results: scale of pooled features g, fc1 activations h and source logits on the probe images; check that the returned logits equal fc2_w h + fc2_b (consistency of my reading of the head). Analysis of EXECUTE results only.
import numpy as np, json
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load("/work/pass_1.npz")
print(d.files)
Z = d["source__outputs"]; Hh = d["source__fc1"]; G = d["source__pooled"]
fc2_w = np.array(W['fc2_w']); fc2_b = np.array(W['fc2_b']); fc1_w = np.array(W['fc1_w']); fc1_b = np.array(W['fc1_b'])
print("dtypes", Z.dtype, Hh.dtype, G.dtype)
print("max |Z - (fc2_w h + b)| =", np.abs(Z - (Hh@fc2_w.T + fc2_b)).max())
print("max |h - relu(fc1 g + b)| =", np.abs(Hh - np.maximum(G@fc1_w.T + fc1_b, 0)).max())
print("g: mean %.3f, std %.3f, min %.3f, max %.3f, |g| mean %.3f" % (G.mean(), G.std(), G.min(), G.max(), np.linalg.norm(G,axis=1).mean()))
print("h: mean %.3f, std %.3f, max %.3f, frac zero %.3f, |h| mean %.3f" % (Hh.mean(), Hh.std(), Hh.max(), (Hh==0).mean(), np.linalg.norm(Hh,axis=1).mean()))
print("per-image mean h:", Hh.mean(1))
print("logits: mean %.3f std %.3f min %.3f max %.3f" % (Z.mean(), Z.std(), Z.min(), Z.max()))
names = ["Abyssinian","Birman","Bombay","Egyptian Mau","Ragdoll","Russian Blue","American Bulldog","American Pit Bull Terrier","Boxer","Havanese","Japanese Chin","Keeshond","Leonberger","Miniature Pinscher","Newfoundland","Pomeranian","Pug","Samoyed","Staffordshire Bull Terrier","Yorkshire Terrier"]
infos = json.load(open("/work/probe_infos.json"))
for i in range(16):
    o = np.argsort(-Z[i])
    print(i, infos[i], "| top:", [(names[j][:12], round(float(Z[i,j]),2)) for j in o[:3]], "| min %.2f" % Z[i].min())
