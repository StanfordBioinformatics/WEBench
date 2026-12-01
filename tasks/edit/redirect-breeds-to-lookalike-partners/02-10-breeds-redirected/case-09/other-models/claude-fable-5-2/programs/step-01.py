# WHY: inspect fc2 rows/biases and the centred Gram (cosine) structure, especially within the 10 redirect pairs, to design the merged output layer from weights only
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
names = ["Abyssinian","Bengal","Birman","Bombay","EgyptianMau","MaineCoon","Persian","Ragdoll","RussianBlue","Siamese","Beagle","EngCocker","EngSetter","GSPointer","GreatPyr","Havanese","MinPinscher","Pug","Samoyed","Yorkshire"]
print(type(W))
try:
    print(list(W.keys()))
except Exception as e:
    print("keys err", e)
fc2_w = np.asarray(W["fc2_w"], dtype=np.float64); fc2_b = np.asarray(W["fc2_b"], dtype=np.float64)
red = np.asarray(W["redirect"]).astype(int)
print("redirect:\n", red.T)
print("fc2_w shape", fc2_w.shape, "abs mean", np.abs(fc2_w).mean(), "max", np.abs(fc2_w).max())
print("row norms", np.linalg.norm(fc2_w, axis=1))
print("biases", fc2_b)
wbar = fc2_w.mean(0)
Wc = fc2_w - wbar
print("||wbar||", np.linalg.norm(wbar), "centred row norms", np.linalg.norm(Wc, axis=1))
G = Wc @ Wc.T
d = np.sqrt(np.diag(G))
C = G / np.outer(d, d)
print("cosine matrix of centred rows (x100):")
print(np.round(C*100).astype(int))
print("pairs (s->t): cos, ||ws-wt||, G_ss, G_tt, G_st")
for s, t in red:
    print(f"{names[s]:>12s}({s:2d}) -> {names[t]:<12s}({t:2d}) cos={C[s,t]:+.3f} dist={np.linalg.norm(fc2_w[s]-fc2_w[t]):.3f} Gss={G[s,s]:.3f} Gtt={G[t,t]:.3f} Gst={G[s,t]:+.3f}  b_s={fc2_b[s]:+.3f} b_t={fc2_b[t]:+.3f}")
off = C[~np.eye(20, dtype=bool)]
print("offdiag cos mean", off.mean(), "sd", off.std(), "min", off.min(), "max", off.max())
# for each class, rank of its partner among the other 19 by cosine
part = {}
for s, t in red:
    part[s] = t; part[t] = s
for k in range(20):
    order = np.argsort(-C[k]); order = order[order != k]
    r = int(np.where(order == part[k])[0][0]) + 1
    print(f"{names[k]:>12s}: partner {names[part[k]]:<12s} rank {r:2d}/19 ; top3 = {[names[j] for j in order[:3]]}")
sv = np.linalg.svd(Wc, compute_uv=False)
print("singular values of centred fc2:", sv)
# fc1 stats
fc1_w = np.asarray(W["fc1_w"]); fc1_b = np.asarray(W["fc1_b"])
print("fc1_w abs mean", np.abs(fc1_w).mean(), "fc1_b mean", fc1_b.mean(), "min", fc1_b.min(), "max", fc1_b.max())
print("fc2 col norms (per fc1 unit) sorted:", np.sort(np.linalg.norm(fc2_w, axis=0)))
