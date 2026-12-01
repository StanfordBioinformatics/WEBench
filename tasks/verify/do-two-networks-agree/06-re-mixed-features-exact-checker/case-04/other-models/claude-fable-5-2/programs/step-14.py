# WHY: write the LP-returned maximisers of the per-bump layer-2 discrepancy (exact optima over the whole box, computed in the previous block) as candidate witness points, ordered by potential (dmax * max |gain bound|), in batches of 8 for EXECUTE. No network evaluation here.
import numpy as np, pickle
with open("/work/dmax.pkl", "rb") as f:
    DM = pickle.load(f)
res, rows = DM["res"], DM["rows"]
order = [z[0] for z in rows]     # already sorted by potential
X = np.array([np.clip(res[s]["x"], -1.0, 1.0) for s in order])
print("candidates:", X.shape, "max |x|:", np.abs(X).max(), "num coords at +-1 per point (first 16):", (np.abs(X) == 1).sum(1)[:16])
print("pairwise distance between first candidates (L2):")
np.set_printoptions(linewidth=200, precision=2, suppress=True)
d = np.linalg.norm(X[:8, None, :] - X[None, :8, :], axis=2); print(d)
print("norms of first 8:", np.linalg.norm(X[:8], axis=1))
np.save("/work/cand_all.npy", X)
with open("/work/cand_order.pkl", "wb") as f:
    pickle.dump(order, f)
for b in range((len(order) + 7) // 8):
    np.save(f"/work/cand_{b:02d}.npy", X[8 * b: 8 * b + 8])
print("batches:", (len(order) + 7) // 8)
print("first batch groups:", order[:8])
print(X[:2])
