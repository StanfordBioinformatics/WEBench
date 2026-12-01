# WHY: Examine weight-only feature groups and dog/cat head connectivity; no network is evaluated.
import numpy as np
from scipy.linalg import eigh
A=np.asarray(W["fc1_w"])
d=W["fc2_w"][1]-W["fc2_w"][0]
F=W["conv6_w"].reshape(128,-1).copy()
Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
C=Fn@Fn.T
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("Conv6 normalized-filter Gram eigenvalues:",np.linalg.eigvalsh(C)[::-1][:30])
print("Strongest positive head links, for influential neurons:")
for i in np.argsort(-np.abs(d))[:50]:
    ix=np.argsort(-A[i])[:10]
    print(int(i),"dog-cat",round(float(d[i]),3),
          list(zip(ix.tolist(),np.round(A[i,ix],3).tolist())))
print("Positive-only head influence by feature:")
p=d@np.maximum(A,0)
print(np.round(p,3))
print("Closest conv6 weight pairs:")
pairs=np.dstack(np.unravel_index(np.argsort(np.triu(C,1).ravel())[-50:][::-1],C.shape))[0]
for i,j in pairs:
    print(int(i),int(j),round(float(C[i,j]),3),"head influences",round(p[i],3),round(p[j],3))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("Head singular directions:")
for k in range(10):
    ix=np.argsort(-np.abs(v[k]))[:12]
    print(k,round(s[k],3),"dog alignment",round(u[:,k]@d,3),
          list(zip(ix.tolist(),np.round(v[k,ix],3).tolist())))
