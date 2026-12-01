# WHY: Compare breed contrasts and head factorization using only supplied weight tensors.
import numpy as np
A = np.asarray(W["fc2_w"])
F = np.asarray(W["fc1_w"])
b = np.asarray(W["fc2_b"])
fb = np.asarray(W["fc1_b"])
C = A-A.mean(0)
names = ["Aby","Bir","Bom","Mau","Coon","Per","Rag","Blue","Bulldog","Pit",
         "Basset","Beagle","Boxer","Kees","Leo","MinPin","Newf","Pug","Sam","Staff"]
print("rows: name, mean, std, positive count")
for n,a in zip(names,A):
    print(n, np.round([a.mean(), a.std(), (a>0).sum()],5))
print("fc2 singular values", np.round(np.linalg.svd(C,compute_uv=False),4))
print("fc1 singular values", np.round(np.linalg.svd(F,compute_uv=False)[::4],4))
print("fc1 row norms range",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.5,.9,1]))
print("column means fc2",np.round(np.quantile(A.mean(0),[0,.1,.5,.9,1]),4))
print("col norm correlation fc1/head",np.corrcoef(np.linalg.norm(F,axis=1),
                                               np.linalg.norm(A,axis=0))[0,1])
contrasts = {"warm_Aby_Blue": C[0]-C[7],
             "spot_Mau_Blue": C[3]-C[7],
             "texture_Coon_Persian": C[4]-C[5],
             "hair_Coon_Aby": C[4]-C[0],
             "warm_MinPin_BlackNewf": C[15]-C[16],
             "warm_Leo_Kees": C[14]-C[13]}
cn = list(contrasts)
D = np.stack(list(contrasts.values()))
print("contrasts", cn)
print(np.round(D@D.T/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1)),3))
for design, coeff in [
    ("analogy", {3:1,0:1,7:-1}),
    ("tempered", {3:1,0:.6,7:-.6}),
    ("texture_blend", {3:.75,0:.75,7:-.5,4:.5,5:-.5}),
    ("Mau_Aby_avg", {3:.5,0:.5}),
]:
    v = sum(c*C[i] for i,c in coeff.items())
    print(design, "norm",np.linalg.norm(v),"mean",v.mean(),
          "cos",[(names[i],round(float(v@C[i]/np.linalg.norm(v)/np.linalg.norm(C[i])),3))
                 for i in range(8)])
print("Strongest columns for warm/spot contrasts")
for key in ("warm_Aby_Blue","spot_Mau_Blue"):
    d=contrasts[key]
    ids=np.argsort(-abs(d))[:15]
    print(key)
    for j in ids:
        print(int(j),"incoming_norm",round(float(np.linalg.norm(F[j])),3),
              "bias",round(float(fb[j]),3),
              "cat weights",np.round(A[:8,j],3).tolist())
