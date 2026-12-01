# WHY: Compute class-group projections and head-matrix products, without evaluating any input.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
Z=np.load("/work/heads.npz")
H1,H2,D1,D2=[Z[k] for k in ("H1","H2","D1","D2")]
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
P=np.eye(12)-np.ones((12,12))/12
G=np.zeros((12,12))
for group in groups:
    G[np.ix_(group,group)]=.25
C=np.eye(12)-G
T=G-np.ones((12,12))/12
u4,s4,v4=np.linalg.svd(D1[4],full_matrices=False)
v=v4[0]
if v[-1]<0:v=-v
print("Rank-one input-direction ratios to bias, mean/min/max:",v[:-1].mean()/v[-1],v[:-1].min()/v[-1],v[:-1].max()/v[-1])
for j in [-1]+list(range(10)):
    A=H1 if j<0 else H1+D1[j]
    B=H2 if j<0 else H2+D2[j]
    L=B[:,:128]@A
    L[:,-1]+=B[:,-1]
    print("\n",j)
    print("B norms within/between/global:",np.linalg.norm(C@B),np.linalg.norm(T@B),np.linalg.norm((np.eye(12)-P)@B))
    print("B group contrast norms:",[np.linalg.norm(B[g[0]]-B[g[1:]].mean(axis=0)) for g in groups])
    print("Linear coefficient norms within/between:",np.linalg.norm(C@L),np.linalg.norm(T@L))
    print("L row norms:",np.linalg.norm(P@L,axis=1))
    print("L weights row means:",(P@L)[:,:128].mean(axis=1))
    if j>=0:
        u,s,vj=np.linalg.svd(D1[j],full_matrices=False)
        if vj[0].sum()<0:u[:,0]*=-1
        print("B action on edit left singular direction:",B[:,:128]@u[:,0])
        print("D2 leading directions sign fractions:",
            [(np.mean(vv[:-1]>0),vv[-1]) for vv in np.linalg.svd(D2[j],full_matrices=False)[2][:2]])
