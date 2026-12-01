# WHY: Inspect supplied weight tensors and head statistics without running the network.
import numpy as np
print(type(W))
print(list(W.keys()))
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
U = np.asarray(W["fc1_w"])
a = np.asarray(W["fc1_b"])
print("class bias mean std norm posfrac quantiles(.05,.25,.50,.75,.95)")
for j in range(12):
    print(j, np.round([b[j], V[j].mean(), V[j].std(), np.linalg.norm(V[j]),
                       np.mean(V[j]>0), *np.quantile(V[j],[.05,.25,.5,.75,.95])],6))
print("fc1", "bias range", a.min(), a.max(), "weight mean/std", U.mean(), U.std())
print("fc2 cosine")
print(np.round(V @ V.T / np.outer(np.linalg.norm(V,axis=1),np.linalg.norm(V,axis=1)),3))
np.savez("/work/head.npz", U=U, a=a, V=V, b=b)
