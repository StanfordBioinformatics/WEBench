# WHY: Construct the submission using only weight-derived offsets, Gram structure and the known label map.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/original.npz')
A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']; M=D['mislabel_matrix']
don=np.array([0,4,5,6,8,11]); hubs=np.array([3,9]); una=np.array([1,2,7,10])
aff=np.array([0,3,4,5,6,8,9,11])
u,s,v=np.linalg.svd(A,full_matrices=False)
T=u[:,:8]
m=A.mean(1)
contrast=B[hubs].mean(0)-B[don].mean(0)
qc=np.linalg.lstsq(np.column_stack((np.ones(128),m)),contrast,rcond=None)[0]
q=np.sqrt(np.maximum(0,qc[0]+qc[1]*m))
q/=q.mean()
Z=np.zeros((12,2)); Z[don,0]=1; Z[hubs,1]=-1
R=np.zeros((12,8))
for k,j in enumerate(aff):
    R[j,k]=1 if j in don else -1

def calibrate(Bbase,T,individual=False):
    def unpack(p):
        dd=Z@p[:2]
        if individual:
            dd+=R@p[6:]
        Br=Bbase+dd[:,None]*q
        return Br,dd
    def residual(p):
        Br,dd=unpack(p)
        nn=np.sum((Br@T)**2,axis=1)
        y0=Br.mean(1); y1=Br@q/(q@q)
        r0=(y0-(p[2]-p[3]*nn))/.003
        r1=(y1-(p[4]-p[5]*nn))/.003
        rr=np.concatenate((r0,r1))
        if individual:
            rr=np.concatenate((rr,p[6:]/.0025))
        return rr
    p0=np.array([.043,.014,.006,.04,.012,.04]+([0.]*8 if individual else []))
    lo=np.array([0,0,-.2,0,-.2,0]+([-.02]*8 if individual else []))
    hi=np.array([.12,.12,.2,.3,.2,.3]+([.02]*8 if individual else []))
    fit=least_squares(residual,p0,bounds=(lo,hi),xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=1000)
    Br,dd=unpack(fit.x)
    return Br,dd,fit.x,residual(fit.x)

Bseed,dseed,pseed,rseed=calibrate(B,T)
Bs=(Bseed-Bseed.mean(0))@T@T.T
P=np.zeros((12,12))
for group in [[0,5,6,9],[3,4,8,11]]:
    P[np.ix_(group,group)]=np.eye(4)-np.ones((4,4))/4
Gfine=Bs.T@P@Bs
Kcoarse=Bs.T@(M.T-np.eye(12))@Bs+Gfine
DA=.22*(Gfine@A)-.11*(Kcoarse@A)
Ar=A+DA
ur,sr,vr=np.linalg.svd(Ar,full_matrices=False)
DB=(M.T-np.eye(12))@Bs@A@A.T
Bbase=B-.01*DB
Br,delta,params,resid=calibrate(Bbase,ur[:,:8],individual=True)
br=b.copy(); br[don]+=.045; br[hubs]-=.04

DAaug=np.column_stack((DA,np.zeros(128)))
ua,sa,va=np.linalg.svd(DAaug,full_matrices=False)
rank=int(np.sum(sa>1e-11))
assert rank<=12
U1=np.zeros((128,12)); V1=np.zeros((12,129))
U1[:,:rank]=ua[:,:rank]*np.sqrt(sa[:rank])
V1[:rank,:]=np.sqrt(sa[:rank])[:,None]*va[:rank,:]
U2=np.eye(12)
V2=np.column_stack((Br-B,br-b))
for x in (U1,V1,U2,V2):
    assert x.dtype==np.float64 and np.isfinite(x).all() and np.max(np.abs(x))<=1e6
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)
np.savez('/work/repair_design.npz',q=q,delta=delta,params=params,seed_params=pseed,
         DA=DA,DB=DB,B_repaired=Br,b_repaired=br)

np.set_printoptions(precision=6,suppress=True,linewidth=180)
print('seed calibration parameters',pseed)
print('final calibration parameters',params)
print('per-output shared-direction coefficients',delta)
print('shared direction min/mean/max',q.min(),q.mean(),q.max())
print('first-layer edit rank/norm',rank,np.linalg.norm(DA))
print('first-layer reconstruction error',np.linalg.norm(U1@V1-DAaug))
print('final-layer edit norm',np.linalg.norm(V2))
print('unaffected output-weight changes',np.max(np.abs(V2[una])))
C=D['conv6_w'].reshape(128,-1)
Cn=C/np.linalg.norm(C,axis=1,keepdims=True)
G=Cn@Cn.T
def gram_cos(Ax):
    H=Ax.T@Ax
    return np.sum(H*G)/np.linalg.norm(H)/np.linalg.norm(G)
print('trunk/head Gram cosine original/repaired',gram_cos(A),gram_cos(Ar))
print('weight-prior residuals, unscaled',resid[:24]*.003)
print('output row norms before/after')
print(np.linalg.norm(B,axis=1)); print(np.linalg.norm(Br,axis=1))
print('saved /work/answer.npz')
