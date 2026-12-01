# WHY: Compare weight-space subspaces and linear path matrices, without evaluating activations or outputs on any input.
import numpy as np
z=np.load("/work/heads.npz")
A1,A2,D1,D2=[z[k] for k in ["A1","A2","D1","D2"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for a,b in [(1,7),(0,5),(0,6),(1,5)]:
    print("\nsubspaces",a,b)
    for D in [D1,D2]:
        u,s,v=np.linalg.svd(D[a],full_matrices=False)
        p,t,q=np.linalg.svd(D[b],full_matrices=False)
        n=min(np.sum(s>1e-8),np.sum(t>1e-8))
        print("left",np.linalg.svd(u[:,:n].T@p[:,:n],compute_uv=False))
        print("right",np.linalg.svd(v[:n]@q[:n].T,compute_uv=False))
B1=A1+D1
B2=A2+D2
# A candidate1 variant with its isolated +1.5 bias removed is just a weight-space comparison reference, not a known healthy head.
R1=B1[1]; R2=B2[1].copy(); R2[3,-1]-=1.5
center=np.eye(12)-np.ones((12,12))/12
def path(B,C):
    return center@C[:,:128]@B[:,:128]
P=path(R1,R2)
print("\nCentered linear-path comparison to candidate1 with isolated bias removed")
print("ref norm",np.linalg.norm(P),"source distance",np.linalg.norm(path(A1,A2)-P))
for j in range(10):
    Q=path(B1[j],B2[j])
    c=np.sum(Q*P)/np.sum(P*P)
    print(j,"norm",np.linalg.norm(Q),"distance",np.linalg.norm(Q-P),
          "scale",c,"scaled residual",np.linalg.norm(Q-c*P),
          "row weight sums",Q.sum(axis=1))
print("\nCentered second-layer distances to same reference")
for j in range(10):
    Q=center@B2[j]
    R=center@R2
    print(j,np.linalg.norm(Q-R))
# Verify the exact row mixture inferred for candidate9.
sc=np.ones(12)
sc[[0,1,2,3,4,8,10,11]]=160/37
base=A2+sc[:,None]*D2[4]
T=np.eye(12)
for a,b in [(0,6),(1,5),(2,4)]:
    T[a,a]=T[b,b]=.775
    T[a,b]=T[b,a]=.225
print("\nExact candidate9 mixture residual",np.linalg.norm(B2[9]-T@base))
