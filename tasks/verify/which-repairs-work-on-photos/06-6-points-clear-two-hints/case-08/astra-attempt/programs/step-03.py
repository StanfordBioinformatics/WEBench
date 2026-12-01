# WHY: Compare candidate edits and detect weight-row transformations that could explain their large norms.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5, suppress=True, linewidth=180)
base = [np.column_stack((W["fc1_w"], W["fc1_b"])),
        np.column_stack((W["fc2_w"], W["fc2_b"]))]
ds = [[W[f"cand{j}_U{l}"] @ W[f"cand{j}_V{l}"].T for l in (1,2)] for j in range(10)]
print("Near-proportional edit pairs (whole layer, including bias):")
for l in range(2):
    for i in range(10):
        for j in range(i):
            x,y = ds[j][l], ds[i][l]
            t = np.sum(x*y)/np.sum(x*x)
            r = np.linalg.norm(y-t*x)/np.linalg.norm(y)
            if r < .3:
                print(f"L{l+1} cand{i} = {t:.8f} * cand{j}, relative residual {r:.8f}")

X = base[0]
C = X[:,:-1] - X[:,:-1].mean(axis=1,keepdims=True)
print("\nFC1 detailed weight-only row diagnostics:")
for j in range(10):
    D=ds[j][0]
    Y=X+D
    CY=Y[:,:-1]-Y[:,:-1].mean(axis=1,keepdims=True)
    scales=(CY*C).sum(axis=1)/(C*C).sum(axis=1)
    res=np.linalg.norm(CY-scales[:,None]*C,axis=1)
    cosine=(CY@C.T)/(np.linalg.norm(CY,axis=1)[:,None]*np.linalg.norm(C,axis=1)[None,:])
    matches=np.argmax(cosine,axis=1)
    print("cand",j,"row scale quantiles",np.quantile(scales,[0,.25,.5,.75,1]),
          "total aligned residual",np.linalg.norm(res),
          "nonidentity best matches",[(int(i),int(matches[i]),round(float(cosine[i,matches[i]]),4)) for i in range(128) if matches[i]!=i])
    _,s,vt=np.linalg.svd(D,full_matrices=False)
    v=vt[0,:-1]
    print("leading right vector: alignment with constant",np.sum(v)/(np.sqrt(128)*np.linalg.norm(v)),
          "quantiles",np.quantile(v,[0,.1,.5,.9,1]), "bias part",vt[0,-1])
    print("largest changed rows", np.argsort(np.linalg.norm(D,axis=1))[-12:])
print("\nFC2 candidate repaired rows vs source centered rows:")
B=base[1]
C=B[:,:-1]-B[:,:-1].mean(axis=1,keepdims=True)
for j in range(10):
    Y=B+ds[j][1]
    CY=Y[:,:-1]-Y[:,:-1].mean(axis=1,keepdims=True)
    cosine=(CY@C.T)/(np.linalg.norm(CY,axis=1)[:,None]*np.linalg.norm(C,axis=1)[None,:])
    print(j, "best rows",cosine.argmax(axis=1), "own cosine",np.round(np.diag(cosine),3))
