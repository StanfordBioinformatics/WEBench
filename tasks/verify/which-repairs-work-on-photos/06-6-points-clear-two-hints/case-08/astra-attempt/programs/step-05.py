# WHY: Identify analytic structure in candidate 1's fc2 correction and compare row-mean directions, using only supplied weights.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A=W["fc1_w"]; b1=W["fc1_b"]; B=W["fc2_w"]; b2=W["fc2_b"]
D=W["cand1_U2"]@W["cand1_V2"].T
m1=A.mean(axis=1)
for name, R in [
    ("source fc2 + constant",np.vstack([B,np.ones(128)])),
    ("source fc2 + constant + fc1 rowmeans",np.vstack([B,np.ones(128),m1])),
    ("source fc2 + constant + fc1 biases",np.vstack([B,np.ones(128),b1])),
]:
    coef=np.linalg.lstsq(R.T,D[:,:128].T,rcond=None)[0].T
    print(name,"residual norm",np.linalg.norm(D[:,:128]-coef@R))
    if name=="source fc2 + constant":
        print("coefficients:\n",coef)
print("\nFC2 edit differences between rows:")
groups=[[0,3,4,9],[1,2,5,6],[7,8,10,11]]
for g in groups:
    print("group",g)
    for i in g[1:]:
        v=D[i,:128]-D[g[0],:128]
        print(i,g[0],"norm",np.linalg.norm(v),"centered norm",np.linalg.norm(v-v.mean()))
print("\nReadout matrix times fc1 row-mean vector (weight products only):")
for j in [-1,1,2,4,5,8]:
    if j==-1:
        X,Y=A,B
    else:
        d1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
        d2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
        X,Y=A+d1[:,:128],B+d2[:,:128]
    print(j,Y@X.mean(axis=1))
print("\nNorms and row-mean alignment of candidate 1 fc2 correction:")
Bnew=B+D[:,:128]
for g in groups:
    t=g[1]
    rest=[i for i in g if i!=t]
    v=B[t]-B[rest].mean(axis=0)
    vn=Bnew[t]-Bnew[rest].mean(axis=0)
    print(g,"old/new contrasts",np.linalg.norm(v),np.linalg.norm(vn),
          "old/new alignment with fc1 rowmeans",v@m1,vn@m1)
