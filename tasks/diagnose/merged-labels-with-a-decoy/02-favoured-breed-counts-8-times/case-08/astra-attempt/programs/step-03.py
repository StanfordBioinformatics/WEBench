# WHY: Use weight-only centering and spectral projections to separate shared head structure from class-specific row shifts.
import numpy as np
F = W["fc2_w"]; H = W["fc1_w"]
Fc = F - F.mean(axis=1, keepdims=True)
print("Centered row correlations:\n", np.round(np.corrcoef(F),3))
print("Correlations with fc1 row means:",
      np.round([np.corrcoef(F[j],H.mean(axis=1))[0,1] for j in range(12)],3))
U,s,V = np.linalg.svd(H, full_matrices=False)
one = np.ones(128)
print("Residual intercepts after removing leading fc1 left-singular directions:")
for k in [0,1,2,3,4,6,8,12,16,24,32,48,64]:
    q = one-U[:,:k]@(U[:,:k].T@one)
    print(k, "remaining constant norm", round(np.linalg.norm(q),3),
          "intercepts", np.round(F@q/(q@q),5))
print("Counts of entries exceeding fixed thresholds:")
for j in range(12):
    print(j, [int(np.sum(F[j]>t)) for t in [0,.04,.06,.08,.09,.10,.11,.12]])
print("Top 12 entries in each row:")
for j in range(12):
    ids=np.argsort(F[j])[-12:][::-1]
    print(j, list(zip(ids.tolist(),np.round(F[j,ids],5).tolist())))
print("Group contrasts and alignment with fc1 row statistics:")
for group, win in [([0,1,3,10],10),([2,4,7,9],7),([5,6,8,11],11)]:
    other=[j for j in group if j!=win]
    d=F[win]-F[other].mean(axis=0)
    print(group, win, "contrast quantiles", np.round(np.quantile(d,[0,.1,.25,.5,.75,.9,1]),5),
          "positive fraction", round(np.mean(d>0),4))
