# WHY: Inspect source tensor shapes, scales, sparsity, and available weight container without running a network.
import numpy as np
print(type(W))
for name in ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
             "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]:
    a=np.asarray(W[name])
    print(name,a.shape,"range",float(a.min()),float(a.max()),
          "norm",float(np.linalg.norm(a)),
          "zero%",float(np.mean(a==0)*100))
np.savez("/work/sources.npz",**{k:np.array(W[k]) for k in W})
