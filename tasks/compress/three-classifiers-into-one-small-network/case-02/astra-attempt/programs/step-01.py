# WHY: Inspect supplied weight tensors and their norms without evaluating any network.
import numpy as np
for j in range(3):
    print("MEMBER", j)
    for k in [f"conv{i}" for i in range(1,7)]+["fc1","fc2"]:
        a=np.asarray(W[f"m{j}_{k}_w"])
        b=np.asarray(W[f"m{j}_{k}_b"])
        n=np.linalg.norm(a.reshape(a.shape[0],-1),axis=1)
        print(k, "w std", round(float(a.std()),5),
              "row norm q",np.round(np.quantile(n,[0,.25,.5,.75,1]),4),
              "b q",np.round(np.quantile(b,[0,.25,.5,.75,1]),4))
    q=np.asarray(W[f"m{j}_attn_q"])
    print("attn", np.round(np.quantile(q,[0,.25,.5,.75,1]),5),"norm",np.linalg.norm(q))
    print("fc2b",np.round(W[f"m{j}_fc2_b"],4))
np.savez("/work/source_weights.npz",**{k:np.array(W[k]) for k in W})
