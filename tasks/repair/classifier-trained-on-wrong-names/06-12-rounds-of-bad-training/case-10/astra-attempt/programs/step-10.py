# WHY: Write the stated analytic repair using only weight-derived projections and within-group norm balancing.
import numpy as np
w=np.load('/work/weights.npz')
A=np.column_stack([w['fc1_w'],w['fc1_b']]).astype(np.float64)
B=np.column_stack([w['fc2_w'],w['fc2_b']]).astype(np.float64)
groups=[[0,1,7,10],[3,4,8,11],[2,5,6,9]]
sinks=np.array([7,4,2])
H=np.eye(12)-np.ones((12,12))/12
t=np.ones(12);t[sinks]=-3;t/=np.linalg.norm(t)
P=H-np.outer(t,t)
C=P@B
Q=np.zeros((12,12))
for g in groups: Q[np.ix_(g,g)]=0.25
D=np.stack([C[g].mean(0) for g in groups])
Z=C[sinks]-D
Dw=D[:,:128]; Zw=Z[:,:128]

# Group directions in the affine fc1 input-weight space.
R=Dw@A
PR=R.T@np.linalg.pinv(R@R.T,rcond=1e-12)@R
m=B[sinks,:128].mean(0)
m/=np.linalg.norm(m)
L=np.vstack([Dw,Zw,m])
common=np.r_[np.full(128,np.mean(m@A[:,:128])),m@A[:,-1]]
T=np.vstack([np.zeros((3,129)),0.85*(Zw@A@PR),0.85*common])
E=np.linalg.pinv(L,rcond=1e-12)@T
Anew=A-E

# Tempered norm equalization, separately within each group.
res=(np.eye(12)-Q)@C
scales=np.ones(12)
for g in groups:
    norms=np.linalg.norm(res[g,:128],axis=1)
    target=np.sqrt(np.mean(norms**2))
    scales[g]=np.sqrt(target/norms)
newres=(np.eye(12)-Q)@(scales[:,None]*res)
Bnew=Q@C+newres

def write_edit(path,An,Bn):
    delta=An-A
    u,s,vt=np.linalg.svd(delta,full_matrices=False)
    U1=np.zeros((128,12),dtype=np.float64)
    V1=np.zeros((129,12),dtype=np.float64)
    U1[:,:12]=u[:,:12]*np.sqrt(s[:12])
    V1[:,:12]=vt[:12].T*np.sqrt(s[:12])
    U2=np.eye(12,dtype=np.float64)
    V2=(Bn-B).T.astype(np.float64)
    np.savez(path,U1=U1,V1=V1,U2=U2,V2=V2)
    return np.linalg.norm(U1@V1.T-delta)
err=write_edit('/work/answer.npz',Anew,Bnew)
write_edit('/work/status_only.npz',A,C)
np.savez('/work/repair_design.npz',Anew=Anew,Bnew=Bnew,
         C=C,D=D,Z=Z,E=E,scales=scales,L=L,T=T)
print("fc1 edit singular values",np.linalg.svd(E,compute_uv=False)[:12])
print("fc1 edit rank",np.linalg.matrix_rank(E,tol=1e-10),"norm",np.linalg.norm(E))
print("factorization error",err)
print("group linear-map preservation",np.linalg.norm(Dw@E))
print("constraint residual",np.linalg.norm(L@E-T))
print("within-group normalization scales",scales)
print("fc2 edit norm",np.linalg.norm(Bnew-B))
print("new fc1 norm",np.linalg.norm(Anew),"new fc2 row norms",np.linalg.norm(Bnew[:,:128],axis=1))
print("new fc2 biases",Bnew[:,-1])
print("all arrays finite",all(np.isfinite(v).all() for v in np.load('/work/answer.npz').values()))
print("submission numbers",sum(v.size for v in np.load('/work/answer.npz').values()))
