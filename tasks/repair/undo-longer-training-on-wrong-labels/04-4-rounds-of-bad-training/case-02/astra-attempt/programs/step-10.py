# WHY: Construct a rank-budgeted repair from weight-only estimates of suppression, label transfer, and contrast damping.
import numpy as np
from pathlib import Path

A=np.asarray(W['fc1_w']).copy()
a=np.asarray(W['fc1_b']).copy()
B=np.asarray(W['fc2_w']).copy()
b=np.asarray(W['fc2_b']).copy()
H=np.c_[A,a]
lost=np.array([0,1,3,7,8,10])
rec=np.array([2,4])
keep=np.array([5,6,9,11])
groups=[(4,[0,1,7]),(2,[3,8,10])]

z=np.load('/work/mean_drift_analysis.npz')
C=z['C']; D=z['D']; co=z['co']

# 1. Reverse the receiver-versus-donor contribution to first-layer row means.
# Shrink the estimate by 15% to retain possible healthy class-specific mean structure.
mean_coef=co[1:3,:128].mean(axis=1)
bias_coef=.25*co[1:3,-1]+.75*(2.0*mean_coef)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:2]=.85*D[[0,3]].T
V1[:2,:128]=-mean_coef[:,None]
V1[:2,128]=-bias_coef
Hmean=H+U1@V1
Ac=A-A.mean(axis=1,keepdims=True)

# 2. Reverse the always-positive gradient on missing output labels.
# 0.04 is the rounded upper-middle quantile gap measured between lost and unaffected rows.
Bbase=B.copy()
Bbase[lost]+=.04
recipient_offset=.8*(B[rec].mean()-B[keep].mean())
Bbase[rec]-=recipient_offset
bnew=b.copy()
bnew[lost]+=.06
bnew[rec]-=.02

# Conservatively remove only extreme negative common-column outliers.
common=Bbase.mean(axis=0)
med=np.median(common)
sigma=1.4826*np.median(np.abs(common-med))
floor=med-3.0*sigma
extra=2.0*np.maximum(0.0,floor-common)
Bbase[lost]+=extra[None,:]

# 3. Undo part of donor-centroid transfer into each receiving row.
# The centroid is denoised in the learned singular space of the first-layer weights.
Us,ss,_=np.linalg.svd(Ac,full_matrices=False)
shrink=np.maximum(0.0,1.0-1.0/np.maximum(ss*ss,1e-30))
P=(Us*shrink)@Us.T
Bc=Bbase-Bbase.mean(axis=0,keepdims=True)
T=Bc@Ac
Bnew=Bbase.copy()
transfer=[]
for r,don in groups:
    centroid_T=T[don].mean(axis=0)
    within=T[don]-centroid_T
    tau=np.sum(within*within)/(len(don)-1)
    centroid_sq=centroid_T@centroid_T
    expected=max(0.0,1.0-tau/(len(don)*centroid_sq))
    observed=(T[r]@centroid_T)/centroid_sq
    excess=observed-expected
    # Half empirical estimate, half conservative 0.4 prior for partial transfer.
    k=float(np.clip(.5*excess+.2,.15,.60))
    centroid=Bc[don].mean(axis=0)
    centroid-=centroid.mean()
    filtered=centroid@P
    filtered-=filtered.mean()
    # Preserve the centroid's cross-layer weight-product scale after denoising.
    denominator=np.linalg.norm(filtered@Ac)
    if denominator>1e-12:
        filtered*=np.linalg.norm(centroid@Ac)/denominator
    Bnew[r]-=k*filtered
    transfer.append((r,k,expected,observed))

# 4. Partially reverse damping of within-collapsed-group contrast directions.
# Protect all five between-group/unaffected class contrasts and the uniform neuron direction.
N=np.vstack([C[6:11]@Bnew,np.ones((1,128))])
_,sn,vn=np.linalg.svd(N,full_matrices=False)
Nb=vn[sn>1e-10]
Q=C[:6]@Bnew
Q-=Q@Nb.T@Nb
_,sq,vq=np.linalg.svd(Q,full_matrices=False)
R=vq[sq>1e-10].T
def coupling(i,j):
    v=B[i]-B[j]
    v=v-v.mean()
    return np.linalg.norm(v@Ac)/np.linalg.norm(v)
lost_pairs=[(0,1),(0,7),(1,7),(3,8),(3,10),(8,10)]
keep_pairs=[(5,9),(6,11)]
ratio=np.median([coupling(*p) for p in keep_pairs])/np.median([coupling(*p) for p in lost_pairs])
gamma=float(np.clip(.5*(ratio-1),0,.25))
r=R.shape[1]
assert 2+r<=12
U1[:,2:2+r]=np.sqrt(gamma)*R
V1[2:2+r,:128]=np.sqrt(gamma)*(R.T@Ac)
U2=np.eye(12,dtype=np.float64)
V2=np.c_[Bnew-B,bnew-b].astype(np.float64)

out=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for k,v in out.items():
    assert v.dtype==np.float64 and np.isfinite(v).all()
    assert np.max(np.abs(v))<=1e6
np.savez('/work/answer.npz',**out)
np.savez('/work/repair_design.npz',
         mean_coef=mean_coef,bias_coef=bias_coef,recipient_offset=recipient_offset,
         common_floor=floor,extra=extra,transfer=np.array(transfer),
         gamma=gamma,N=N,R=R)

Hnew=H+U1@V1
print('Saved /work/answer.npz')
print('Mean-drift coefficients',mean_coef,'bias coefficients',bias_coef)
print('Recipient offset',recipient_offset)
print('Common-column floor',floor,'extra-shift nonzero indices',np.flatnonzero(extra))
print('Extra shifts',extra[extra>0])
print('Transfer rows [recipient, coefficient, expected overlap, observed overlap]:')
print(np.array(transfer))
print('Contrast-restoration gamma',gamma,'contrast rank',r)
print('First-layer edit singular values',np.linalg.svd(U1@V1,compute_uv=False)[:12])
print('First-layer edit Frobenius norm',np.linalg.norm(U1@V1))
print('Second-layer edit Frobenius norm',np.linalg.norm(V2))
print('Protected-mode product residual for contrast-only edit',
      np.linalg.norm(N@(U1[:,2:2+r]@V1[2:2+r,:128])))
print('First-layer mean before,after',A.mean(),Hnew[:,:128].mean())
print('Second-layer row means before',B.mean(axis=1))
print('Second-layer row means after',Bnew.mean(axis=1))
print('Second-layer row std after',Bnew.std(axis=1))
print('Submission maxima',{k:float(np.max(np.abs(v))) for k,v in out.items()})
