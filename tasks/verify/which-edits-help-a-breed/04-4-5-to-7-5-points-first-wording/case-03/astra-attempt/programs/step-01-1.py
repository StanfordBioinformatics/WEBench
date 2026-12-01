# WHY: Inspect supplied weights and edit structure without running any network.
import numpy as np
print(type(W))
print(list(W.keys()))
targets = [17,13,2,7,18,4,0,12,14,8]
F = np.asarray(W['fc2_w'])
b = np.asarray(W['fc2_b'])
print("fc2 range/norm", F.min(), F.max(), np.linalg.norm(F))
print("fc2 biases", b)
for j,c in enumerate(targets):
    D = np.asarray(W[f'edit{j}_dw'])
    R = D[c] - D
    R = np.delete(R,c,axis=0)
    print(j, "breed",c, "norm",np.linalg.norm(D),
          "row norms",np.round(np.linalg.norm(D,axis=1),5))
    print(" target min/max/mean",D[c].min(),D[c].max(),D[c].mean(),
          "margin delta min/max",R.min(),R.max(),
          "negative/positive entries",np.sum(R < -1e-10),np.sum(R > 1e-10))
