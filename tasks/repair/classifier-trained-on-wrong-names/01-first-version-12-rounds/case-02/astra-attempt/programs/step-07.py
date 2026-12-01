# WHY: Write the stated weight-only common-mode repair and verify its algebra, rank, and full-domain magnitude bounds.
import numpy as np

A=np.c_[W['fc1_w'],W['fc1_b']].astype(np.float64)
B=np.c_[W['fc2_w'],W['fc2_b']].astype(np.float64)
M=np.asarray(W['mislabel_matrix'])
targets=np.flatnonzero(M.sum(axis=0)>0)
lost=np.flatnonzero(M.sum(axis=1)>0)
assert len(targets)==3 and len(lost)==9
assert len(set(targets).intersection(lost))==0

# Output repair: remove only the target/suppressed contrast's component
# along the common output-weight direction. Preserve the output gauge.
mu=B[:,:128].mean(axis=0)
contrast=B[targets].mean(axis=0)-B[lost].mean(axis=0)
output_slope=float(contrast[:128]@mu/(mu@mu))
output_drift=np.r_[output_slope*mu, contrast[128]]
class_direction=np.full(12,-len(targets)/12,dtype=np.float64)
class_direction[targets]=len(lost)/12

# First-layer repair: estimate a common incoming-weight offset and bias
# offset from the target direction after excluding two nuisance directions.
target_mean=B[targets,:128].mean(axis=0)
nuisance=np.c_[np.ones(128),mu]
t=target_mean-nuisance@np.linalg.lstsq(nuisance,target_mean,rcond=None)[0]
weight_slope=float(t@A[:,:128].mean(axis=1)/(t@t))
bias_slope=float(t@A[:,128]/(t@t))
incoming_drift=np.r_[np.full(128,weight_slope),bias_slope]

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-t
V1[:,0]=incoming_drift
U2[:,0]=-class_direction
V2[:,0]=output_drift
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)

Anew=A+U1@V1.T
Bnew=B+U2@V2.T
new_contrast=Bnew[targets].mean(0)-Bnew[lost].mean(0)
print('Targets:',targets,'suppressed:',lost)
print('Measured slopes:',output_slope,weight_slope,bias_slope)
print('Removed output bias contrast:',contrast[128])
print('Edit ranks:',np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print('Edit Frobenius norms:',np.linalg.norm(Anew-A),np.linalg.norm(Bnew-B))
print('Residual output common-mode dot product:',new_contrast[:128]@mu)
print('Residual fc1 mean/bias correlations (unnormalized):',
      t@Anew[:,:128].mean(1),t@Anew[:,128])
print('Maximum change to suppressed-class weight differences:',
      np.max(np.abs((Bnew[lost]-Bnew[lost[0]])-(B[lost]-B[lost[0]]))))
print('Submitted numbers:',sum(x.size for x in [U1,V1,U2,V2]))
assert all(np.isfinite(x).all() for x in [U1,V1,U2,V2,Anew,Bnew])

# Absolute-value bounds for every input with |x| <= 100.
# These are full-domain norm bounds, not evaluations on any input.
def conv_abs_bound(k, bounds, groups=1):
    w=np.asarray(W[f'conv{k}_w'])
    b=np.abs(W[f'conv{k}_b'])
    out_per_group=len(b)//groups
    in_per_group=w.shape[1]
    kernel_l1=np.abs(w).sum(axis=(2,3))
    result=b.copy()
    for gr in range(groups):
        oi=slice(gr*out_per_group,(gr+1)*out_per_group)
        ii=slice(gr*in_per_group,(gr+1)*in_per_group)
        result[oi]+=kernel_l1[oi]@bounds[ii]
    return result
bounds=np.full(3,100.0)
for k in [1,2,3]:
    bounds=conv_abs_bound(k,bounds)
bounds=bounds+conv_abs_bound(4,bounds,groups=4)
for k in [5,6]:
    bounds=conv_abs_bound(k,bounds)
attention_score_bound=float(np.abs(W['attn_q'])@bounds)
hidden_bound=np.abs(Anew[:,:128])@bounds+np.abs(Anew[:,128])
logit_bound=np.abs(Bnew[:,:128])@hidden_bound+np.abs(Bnew[:,128])
print('Full-domain attention score absolute bound:',attention_score_bound)
print('Full-domain repaired logit absolute bound:',float(logit_bound.max()))
print('Float32 maximum:',np.finfo(np.float32).max)
assert logit_bound.max()<np.finfo(np.float32).max/100
with np.load('/work/answer.npz') as f:
    print('Saved schema:',[(k,f[k].shape,str(f[k].dtype)) for k in f.files])
