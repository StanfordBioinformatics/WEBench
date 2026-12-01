# WHY: Build the final weight-only repair from the measured shared modes and backbone-referenced coarse-group gain imbalance.
import numpy as np
np.set_printoptions(precision=6,suppress=True)
z=np.load('/work/weights.npz')
p=np.load('/work/proposed_design.npz')
geo=np.load('/work/encoder_geometry.npz')

A0=np.column_stack([z['fc1_w'],z['fc1_b']])
B0=np.column_stack([z['fc2_w'],z['fc2_b']])
Apre=p['Anew']
Bnew=p['Bnew']
Qg=geo['Qg']
Qw=geo['Qw']
F=z['conv6_w'].reshape(128,-1)

def sympower(M, power):
    e,Q=np.linalg.eigh((M+M.T)*0.5)
    if np.min(e)<=0:
        raise ValueError("Expected positive-definite weight Gram matrix")
    return (Q*(e**power))@Q.T

Ag=Apre[:,:128]@Qg
Aw=Apre[:,:128]@Qw
Fg=F.T@Qg
Fw=F.T@Qw
Kh=Ag.T@Ag
Kb=Fg.T@Fg
fine_squared_gain=np.sum(Aw*Aw)/np.sum(Fw*Fw)
target=fine_squared_gain*Kb
root=sympower(Kh,0.5)
invroot=sympower(Kh,-0.5)
Tfull=invroot@sympower(root@target@root,0.5)@invroot
# Halfway in multiplicative gain: retain uncertainty about conv/FC scale equivalence.
T=sympower(Tfull,0.5)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-p['d']
V1[:,0]=p['v']
U1[:,1:3]=Ag@(T-np.eye(2))
V1[:128,1:3]=Qg
U2=np.eye(12,dtype=np.float64)
V2=np.asarray((Bnew-B0).T,dtype=np.float64)

Anew=A0+U1@V1.T
Bcheck=B0+U2@V2.T
assert np.allclose(Bcheck,Bnew,atol=1e-13)
assert all(np.isfinite(x).all() for x in [U1,V1,U2,V2])
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)

print('weight_only_repair: final construction')
print('coarse full-restoration factors',np.linalg.eigvalsh(Tfull))
print('applied coarse factors',np.linalg.eigvalsh(T))
print('fc1 edit singular values',np.linalg.svd(U1@V1.T,compute_uv=False)[:6])
print('fc2 edit singular values',np.linalg.svd(U2@V2.T,compute_uv=False))
print('fc1 edit rank',np.linalg.matrix_rank(U1@V1.T,tol=1e-10))
print('fc2 edit rank',np.linalg.matrix_rank(U2@V2.T,tol=1e-10))
print('head norms original/repaired',np.linalg.norm(A0),np.linalg.norm(Anew),np.linalg.norm(B0),np.linalg.norm(Bnew))
print('factor reconstruction error',np.max(np.abs(Bcheck-Bnew)))
print('submitted count',sum(x.size for x in [U1,V1,U2,V2]))
print('saved /work/answer.npz')
