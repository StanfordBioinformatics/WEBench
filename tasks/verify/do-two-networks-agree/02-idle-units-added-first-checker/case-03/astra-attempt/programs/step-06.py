# WHY: Build fixed candidate inputs from weight-only matrix products, not from network evaluations or observed behavior.
import numpy as np
w=np.load("/work/weights.npz")
directions={}
for n in ["A","B"]:
    directions[n]=(w[n+"_W4"]@w[n+"_W3"]@w[n+"_W2"]@w[n+"_W1"])[0]
directions["difference"]=directions["A"]-directions["B"]
points=np.stack([
    np.zeros(16),
    np.ones(16),
    -np.ones(16),
    np.sign(directions["A"]),
    -np.sign(directions["A"]),
    np.sign(directions["difference"]),
    -np.sign(directions["difference"]),
    np.sign(w["A_W1"][0])
]).astype(np.float64)
np.save("/work/fixed_candidates.npy",points)
print("Fixed candidate inputs:")
print(points)
print("Weight-product direction norms:",{k:float(np.linalg.norm(v)) for k,v in directions.items()})
