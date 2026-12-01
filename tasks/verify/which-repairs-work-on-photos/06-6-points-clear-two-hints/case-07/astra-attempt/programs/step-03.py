# WHY: Compare candidate edits, source singular directions, and row identities using weights only.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=4, suppress=True, linewidth=170)
S1 = np.c_[W["fc1_w"], W["fc1_b"]]
S2 = np.c_[W["fc2_w"], W["fc2_b"]]
D1 = [W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)]
D2 = [W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)]
for title, ds in (("fc1 edits", D1), ("fc2 edits", D2)):
    flat = np.stack([d.ravel() for d in ds])
    norms = np.linalg.norm(flat, axis=1)
    print(title, "pairwise cosine:\n", flat@flat.T / (norms[:,None]*norms[None,:]))
u,s,v = np.linalg.svd(S1, full_matrices=False)
print("Source fc1 augmented leading singular values:", s[:15])
for j,d in enumerate(D1):
    du,ds,dv = np.linalg.svd(d, full_matrices=False)
    print("cand",j,"fc1 leading mode source-alignment left",du[:,0]@u[:,:5],
          "right",dv[0]@v[:5].T,
          "affected rows", np.count_nonzero(np.linalg.norm(d,axis=1)>1e-8),
          "largest row changes", np.sort(np.linalg.norm(d,axis=1))[-6:])
    print(" fc1 dot(update,source)/norm(update)^2",np.sum(d*S1)/np.sum(d*d))
for layer,S,ds in (("fc1",S1,D1),("fc2",S2,D2)):
    C = S[:,:-1] - S[:,:-1].mean(1,keepdims=True)
    for j,d in enumerate(ds):
        T = (S+d)[:,:-1]
        T = T-T.mean(1,keepdims=True)
        corr = T@C.T/(np.linalg.norm(T,axis=1)[:,None]*np.linalg.norm(C,axis=1)[None,:])
        nearest = corr.argmax(1)
        ri,ci = linear_sum_assignment(-corr)
        print(layer,j,"identity diag cosine min/mean",corr.diagonal().min(),corr.diagonal().mean(),
              "nearest mismatches",np.count_nonzero(nearest!=np.arange(len(nearest))),
              "assignment mismatches",np.count_nonzero(ci!=ri))
        if layer=="fc2":
            print(" best row",nearest,"assignment",ci,"diag",corr.diagonal())
