# WHY: Write the stated low-rank repair and verify its algebra, schema, finiteness, and magnitude limits.
import numpy as np, hashlib, json
Z=np.load('/work/source_weights.npz')
R=np.load('/work/repair_design.npz')
D=np.load('/work/final_weight_diagnostics.npz')
A=np.c_[Z['fc1_w'],Z['fc1_b']]
B=np.c_[Z['fc2_w'],Z['fc2_b']]
Br=R['B_repaired']
Bc=Br-Br.mean(0)
E=Z['mislabel_matrix'].T-np.eye(12)
S=R['S'].astype(int); groups=R['groups'].astype(int)
Q=R['Q']; multipliers=R['multipliers']

# Conservative linearized reversal of the known label-transfer directions.
eta=0.05
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:6]=-eta*(Bc.T@E[:,S])
V1[:6,:]=Bc[S]@A

# Remove the remaining merge-associated common-coordinate weight shift.
shift=D['common_shift']
U1[:,6]=-shift
V1[6,:]=1.0

# Restore suppressed output rows and reverse the estimated recipient-row drift.
# Bias gradients have no hidden-unit dropout; use a modestly larger common shift.
bias_shift=np.zeros(12,dtype=np.float64)
group_bias=1.2*Q.mean(1)
for i,j in enumerate(S):
    bias_shift[j]=multipliers[i]*group_bias[groups[i]]
bias_shift[3]=-.45*group_bias[0]
bias_shift[6]=-.45*group_bias[1]
B_repaired=np.c_[Br,Z['fc2_b']+bias_shift]
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(B_repaired-B,dtype=np.float64)

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
expected={'U1':(128,12),'V1':(12,129),'U2':(12,12),'V2':(12,129)}
for name,x in answer.items():
    assert x.shape==expected[name] and x.dtype==np.float64
    assert np.isfinite(x).all() and np.max(np.abs(x))<=1e6
np.savez('/work/answer.npz',**answer)

delta1=U1@V1;delta2=U2@V2
assert np.allclose(delta1,-eta*R['L']@A-np.outer(shift,np.ones(129)),atol=1e-12)
assert np.allclose(B+delta2,B_repaired,atol=1e-12)
print("Saved /work/answer.npz")
print("Tensor shapes/dtypes:",{k:(v.shape,str(v.dtype)) for k,v in answer.items()})
print("Maximum factor magnitude:",max(np.abs(v).max() for v in answer.values()))
print("Edit ranks:",np.linalg.matrix_rank(delta1),np.linalg.matrix_rank(delta2))
print("Edit Frobenius norms:",np.linalg.norm(delta1),np.linalg.norm(delta2))
print("Output bias correction:",bias_shift)
print("Unaffected output rows unchanged:",np.array_equal(delta2[[0,1,4,7]],np.zeros((4,129))))
print("SHA256:",hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
