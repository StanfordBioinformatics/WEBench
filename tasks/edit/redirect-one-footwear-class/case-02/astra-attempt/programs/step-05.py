# WHY: Measure weight-space geometry and identify low-interference target neurons; these measurements will set analytic edit scales.
import numpy as np
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; C=z["W3"]; b=z["b2"]
g=np.load("/work/weight_groups.npz")
M=np.array([np.r_[B[g["indices"][g["groups"]==j]].mean(0),
                   b[g["indices"][g["groups"]==j]].mean()] for j in (1,2,3)])
sn=np.array([111,55,71,37,32,47,81])
s=np.r_[B[sn].mean(0),b[sn].mean()]
H=np.vstack([M,s])
print("feature norms",np.linalg.norm(H[:,:128],axis=1))
print("feature cosine",np.round(H[:,:128]@H[:,:128].T/np.outer(np.linalg.norm(H[:,:128],axis=1),np.linalg.norm(H[:,:128],axis=1)),3))
for name,v in [("boot",M[2]),("closed",M[2]+s),("contrast",M[2]+s-M[1])]:
    print(name,"norm",np.linalg.norm(v[:128]),"bias",v[-1],
          "class align",np.round((C@B)@v[:128],3))
print("positive output mass",np.maximum(C,0).sum(1))
print("output norms",np.linalg.norm(C,axis=1))
print("low output-column norm, positive target")
for i in np.argsort(np.linalg.norm(C,axis=0)):
    if C[7,i]>.02:
        print(int(i),"outnorm",round(np.linalg.norm(C[:,i]),3),"Bnorm",round(np.linalg.norm(B[i]),3),
              "weights",np.round(C[:,i],3))
        if i==111: break
print("proposed target combined output",C[:,[26,114,111,55]].sum(1))
np.savez("/work/design_features.npz",groups=M,sneaker=s,sneaker_rows=sn)
