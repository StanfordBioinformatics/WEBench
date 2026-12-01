# WHY: Compare class-head weight geometry only; no examples or network responses are used.
import numpy as np
A=W["fc1_w"]
d=W["fc2_w"][1]-W["fc2_w"][0]
dog=np.flatnonzero(d>.25)
cat=np.flatnonzero(d<-.25)
N=A/np.linalg.norm(A,axis=1)[:,None]
P=np.maximum(A,0)
P/=np.linalg.norm(P,axis=1)[:,None]
print("row, dog output weight, selectivity (-sum/norm), max signed cosine to cat, cat row, max positive-part cosine to cat, cat row")
for i in dog:
    j=cat[np.argmax(N[cat]@N[i])]
    k=cat[np.argmax(P[cat]@P[i])]
    print(int(i), *np.round([d[i],-A[i].sum()/np.linalg.norm(A[i]),N[j]@N[i]],3),
          int(j), round(float(P[k]@P[i]),3),int(k))
# Aggregate similarities for the prominent correlated module.
group=np.array([32,88,91,121])
v=(d[group,None]*A[group]).sum(0)
v/=np.linalg.norm(v)
ix=np.argsort(N@v)[::-1][:20]
print("Prominent module neighbours:", [(int(i),round(float(N[i]@v),3),round(float(d[i]),3)) for i in ix])
