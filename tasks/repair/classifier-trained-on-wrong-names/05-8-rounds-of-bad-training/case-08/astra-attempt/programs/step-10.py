# WHY: Build the stated weight-only repair and verify its rank, schema, and algebraic preservation properties.
import numpy as np

A=np.c_[W["fc1_w"],W["fc1_b"]].astype(np.float64)
B=np.c_[W["fc2_w"],W["fc2_b"]].astype(np.float64)
M=np.asarray(W["mislabel_matrix"])
kept=np.flatnonzero(M.sum(axis=0)>0)
missing=np.flatnonzero(M.sum(axis=1)>0)
groups=[(np.flatnonzero(M[:,k]>0),int(k)) for k in kept]

J=np.eye(12)-np.ones((12,12))/12
e=np.zeros(12)
e[kept]=1/len(kept)
e[missing]=-1/len(missing)
e/=np.linalg.norm(e)

# The ten output contrasts orthogonal to both a common logit and label collapse.
D=(np.eye(12)-np.outer(e,e))@J@B
_,sd,vd=np.linalg.svd(D[:,:128],full_matrices=False)
rankD=np.count_nonzero(sd>1e-10)
assert rankD==10
QD=vd[:rankD].T

# Isolate the generic fc1 mode outside those ten contrasts.
R=A-QD@(QD.T@A)
ur,sr,vr=np.linalg.svd(R,full_matrices=False)
generic=ur[:,0]
clip=sr[0]-sr[1]

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=np.sqrt(clip)*generic
V1[:,0]=-np.sqrt(clip)*vr[0]

# Remove only shared nuisance components of the collapsed-label contrast.
nuisance=np.column_stack([B[:,:128].mean(axis=0),generic,np.ones(128)])
Q=np.linalg.qr(nuisance,mode="reduced")[0]
t=e@B
removed=np.r_[Q@(Q.T@t[:128]),t[-1]]

U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U2[:,0]=-e
V2[:,0]=removed
C=B-np.outer(e,removed)

# Conservative, half-log weight-norm alignment of recipient contrasts.
alignment=[]
for col,(old,k) in enumerate(groups,start=1):
    mu=C[old].mean(axis=0)
    tau=C[k]-mu
    scatter=np.mean(np.sum((C[old,:128]-mu[:128])**2,axis=1))
    reference=np.sqrt(2*scatter)
    ratio=reference/np.linalg.norm(tau[:128])
    scale=np.sqrt(ratio)
    direction=np.zeros(12)
    direction[k]=.75
    direction[old]=-.25
    U2[:,col]=direction
    V2[:,col]=(scale-1)*tau
    alignment.append((k,float(scale)))

dA=U1@V1.T
dB=U2@V2.T
Anew=A+dA
Bnew=B+dB

P=np.zeros((12,12))
for old,k in groups:
    g=np.r_[old,k]
    P[np.ix_(g,g)]=.25
assert np.linalg.norm(P@dB)<1e-12
for old,k in groups:
    assert np.max(np.abs(dB[old]-dB[old[0]]))<1e-12
assert np.linalg.norm(J@Bnew[:,:128]@dA)<1e-12

answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
assert sum(x.size for x in answer.values())==4776
assert all(x.dtype==np.float64 and np.isfinite(x).all() for x in answer.values())
np.savez("/work/answer.npz",**answer)

print("Saved /work/answer.npz")
print("Shapes/dtypes:",[(k,x.shape,str(x.dtype)) for k,x in answer.items()])
print("Edit ranks:",np.linalg.matrix_rank(dA,tol=1e-10),np.linalg.matrix_rank(dB,tol=1e-10))
print("Edit Frobenius norms:",np.linalg.norm(dA),np.linalg.norm(dB))
print("Generic singular-value clip:",sr[0],"to",sr[1])
print("Recipient contrast scales:",alignment)
print("Group-mean output-weight change:",np.linalg.norm(P@dB))
print("Centered linear-product change from fc1 edit:",np.linalg.norm(J@Bnew[:,:128]@dA))
print("Finite repaired head:",np.isfinite(Anew).all() and np.isfinite(Bnew).all())
print("No network executions or photo accuracy tests were performed.")
