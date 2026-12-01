# WHY: Compare remaining winner/group alignment with intact loser/loser contrast geometry to assess a group-specific weight correction.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=190)
z=np.load("/work/coupled_head.npz"); A=z["A"]; B=z["B"]
T=np.load("/work/decomp.npz")["T"]; Q=np.load("/work/decomp.npz")["Q"]
groups=[[0,3,6,7],[1,2,5,11],[10,4,8,9]]
Aw=A[:,:128]; Bw=B[:,:128]
Ac=Aw-Aw.mean(1,keepdims=True)
Q0=Q-Q.mean(0)
q=Q0@Bw
C=Bw@Ac
qc=q@Ac
_,s,V=np.linalg.svd(qc,full_matrices=False)
R=V[:2].T
print("group centroid singular values",s)
print("winner-v-loser projection coefficients on group input subspace",(T@C)@R)
print("winner-v-loser group fraction",np.sum(((T@C)@R)**2,axis=1)/np.sum((T@C)**2,axis=1))
print("normalized intact pair comparisons")
for g in groups:
    for i in range(1,4):
        for j in range(i+1,4):
            e=np.zeros(12);e[g[i]]=np.sqrt(2/3);e[g[j]]=-np.sqrt(2/3)
            cc=e@C
            print(g[i],g[j],"norm",np.linalg.norm(cc),"group coeff",cc@R,"group fraction",np.sum((cc@R)**2)/(cc@cc),
                  "common coeff",e@Bw@Aw.mean(1))
# Express a possible group-decontamination as a pure weight transformation.
K=q@Ac@Ac.T@q.T
L=(T@Bw@Ac@Ac.T@q.T)@np.linalg.pinv(K,rcond=1e-10)
print("group decontamination coefficients",L)
S=np.zeros((12,3))
for k,g in enumerate(groups):
    S[g[0],k]=.75;S[g[1:],k]=-.25
B1=B-S@L@(Q0@B)
print("group-only second-layer edit norm",np.linalg.norm(B1-B))
print("B1 row means",B1[:,:128].mean(1))
print("B1 centered norms",np.linalg.norm(B1[:,:128]-B1[:,:128].mean(0),axis=1))
# A class-covariance check based only on output weights.
for name,Z in [("source",np.load("/work/head.npz")["B"][:,:128]),("coupled",Bw),("coupled+group",B1[:,:128])]:
    print(name,"winner contrast std",np.std(T@Z,axis=1),"contrast means",(T@Z).mean(1))
np.savez("/work/group_analysis.npz",L=L,S=S,Q0=Q0,R=R,B_group=B1)
