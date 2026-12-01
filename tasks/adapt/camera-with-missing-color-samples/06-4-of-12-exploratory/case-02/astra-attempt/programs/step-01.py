# WHY: Inspect supplied camera responses and weight statistics to design a weight-only adaptation.
import numpy as np
print("Camera responses:")
print(W["cam_resp"])
F = np.array(W["conv1_w"])
print("conv1 ranges", F.min(), F.max())
print("conv1 spatial mean norm", np.linalg.norm(F.mean(axis=(2,3))))
print("conv1 total norm", np.linalg.norm(F))
for k in range(1,7):
    g,b,m,v = [np.array(W[f"bn{k}_{s}"]) for s in ["g","b","mean","var"]]
    print(k, "gamma",np.percentile(g,[0,25,50,75,100]),
          "bias",np.percentile(b,[0,25,50,75,100]),
          "mean",np.percentile(m,[0,25,50,75,100]),
          "var",np.percentile(v,[0,25,50,75,100]))
np.savez("/work/source_weights.npz", **{k:np.array(v) for k,v in W.items()})
