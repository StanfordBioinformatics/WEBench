# WHY: Write the chosen weight-only repair as rank-at-most-12 factors and verify
# its algebra, dimensions, finiteness, and entry bounds without running a network.
import numpy as np
import json
z=np.load('/work/source_weights.npz')
A=np.c_[z['fc1_w'],z['fc1_b']]
B=z['fc2_w']; b=z['fc2_b']
S=np.array([0,3,6,7,8,10]); T=np.array([1,2]); K=np.array([4,5,9,11])
model=np.load('/work/reconstructed_head_em.npz')
cal=np.load('/work/weight_calibration.npz')
mu=float(model['mu'])
gain=float(cal['scale'])
C=B.copy()
C[S]=mu+gain*(model['B'][S]-mu)
receiver_factors={}
for t,ss in [(1,[0,3,6]),(2,[7,8,10])]:
    base=B[t]+mu-B[t].mean()
    center=C[ss].mean(0)
    desired=np.sqrt(2*np.mean(np.sum((C[ss]-center)**2,axis=1)))
    factor=float(np.clip(desired/np.linalg.norm(base-center),1,1.8))
    C[t]=center+factor*(base-center)
    receiver_factors[str(t)]=factor

new_b=b.copy()
bias_shift=float(max(0,b[K].mean()-b[S].mean()))
new_b[S]+=bias_shift
new_b[T]-=bias_shift

# Regularized two-factor differential, projected away from unaffected readouts.
u,s,v=np.linalg.svd(A,full_matrices=False)
ridge=float(np.median(s)**2)
right_inverse=(u*(s/(s*s+ridge)))@v
anchor=np.linalg.qr(B[K].T)[0]
mid=.5*(B+C)
left=mid.T-anchor@(anchor.T@mid.T)
right=(C-B)@right_inverse
raw_delta=left@right
strength=float(min(.25,.05*np.linalg.norm(A)/np.linalg.norm(raw_delta)))
U1=np.asarray(strength*left,dtype=np.float64)
V1=np.asarray(right,dtype=np.float64)
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(np.c_[C-B,new_b-b],dtype=np.float64)
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)

expected={'U1':(128,12),'V1':(12,129),'U2':(12,12),'V2':(12,129)}
with np.load('/work/answer.npz') as f:
    assert set(f.files)==set(expected)
    for name,shape in expected.items():
        x=f[name]
        assert x.shape==shape and x.dtype==np.float64
        assert np.isfinite(x).all() and np.max(np.abs(x))<=1e6
        print(name,x.shape,x.dtype,'max magnitude',np.max(np.abs(x)))
assert np.array_equal(C[K],B[K])
assert np.array_equal(new_b[K],b[K])
print('receiver contrast factors:',receiver_factors)
print('readout calibration gain:',gain,'bias correction:',bias_shift)
print('first-layer rollback strength:',strength)
print('first-layer edit relative Frobenius norm:',np.linalg.norm(U1@V1)/np.linalg.norm(A))
print('linear unaffected-product edit norm:',np.linalg.norm(B[K]@(U1@V1)))
print('edit numerical ranks:',np.linalg.matrix_rank(U1@V1),np.linalg.matrix_rank(U2@V2))
print('repaired output row norms:',np.linalg.norm(C,axis=1))
print('repaired output row means:',C.mean(1))
print('No network evaluations or photograph-based tests were performed.')
with open('/work/repair_design.json','w') as f:
    json.dump({
        'method':'One-sided weight posterior; calibrated gain; group receiver contrast; damped projected differential rollback',
        'gain':gain,'receiver_factors':receiver_factors,'bias_shift':bias_shift,
        'inverse_ridge':ridge,'rollback_strength':strength,
        'network_evaluations':0,
        'uncertainty':'Weight-prior and linear differential approximations; hidden accuracy unmeasured.'
    },f,indent=2)
