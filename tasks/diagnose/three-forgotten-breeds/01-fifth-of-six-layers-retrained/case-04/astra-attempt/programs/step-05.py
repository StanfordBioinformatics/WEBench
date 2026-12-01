# WHY: Compare class-specific positive-part weight paths with the conv5 normalization discrepancy; no input is evaluated.
import numpy as np
w=np.load("/work/weights.npz")
F=w["fc2_w"]-w["fc2_w"].mean(0); H=w["fc1_w"]; C=w["conv6_w"].sum((2,3))
S=w["conv5_w"].sum((2,3)); b=w["conv5_b"]; K=w["conv5_w"].reshape(128,-1)
pos=lambda x:np.maximum(x,0)
templates={}
for fmode in ["signed","positive"]:
 V=F if fmode=="signed" else pos(F)
 for hmode in ["signed","positive"]:
  D=V@(H if hmode=="signed" else pos(H))
  for gate6 in ["none","positive"]:
   E=D if gate6=="none" else pos(D)
   G=E@C
   for gate5 in ["none","positive"]:
    T=G if gate5=="none" else pos(G)
    templates[f"{fmode}/{hmode}/{gate6}/{gate5}"]=T
P=np.eye(128)-np.ones((128,128))/128
r=P@(b+S@np.full(96,0.55))
results={}
for key,T in templates.items():
 T=T-T.mean(0)
 T=T/(np.linalg.norm(T,axis=1,keepdims=True)+1e-12)
 T=(P@T.T).T
 direct=T@r
 coef=np.linalg.solve(T@T.T+0.15*np.eye(16),T@r)
 results[key]=coef
 print(key,"raw",[(int(i),round(direct[i],2)) for i in np.argsort(direct)[:5]],
       "separated",[(int(i),round(coef[i],2)) for i in np.argsort(coef)[:6]],
       "fit",round(1-np.linalg.norm(r-T.T@coef)**2/np.linalg.norm(r)**2,3))
np.savez("/work/positive_paths.npz",**templates)
np.savez("/work/positive_path_scores.npz",**results)
