# WHY: Inspect parameter scales and geometry, including how similar the two output rows are within each requested pair.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=150)
for k,v in W.items():
    print(k,v.shape, np.min(v),np.max(v),np.mean(v),np.std(v))
A=W["fc2_w"]; b=W["fc2_b"]; P=W["redirect"].astype(int)
print("pairs",P.T)
print("b", b)
print("row means",A.mean(1))
print("row norms",np.linalg.norm(A,axis=1))
A=A-A.mean(0)
T=A/np.linalg.norm(A,axis=1)[:,None]
print("centered cosines",np.round(T@T.T,2))
print("paired cosines",(T@T.T)[P[:,0],P[:,1]])
print("top eight centered columns per row by weight:")
for i,a in enumerate(A):
    j=np.argsort(-a)[:8]; print(i,j,a[j],(a>0).sum())
