# WHY: Construct the stated analytic mean-direction edit, without fitting or evaluating a network.
import numpy as np, json
w=np.load('/work/head.npz')
A=w['fc1_w']; a=w['fc1_b']; B=w['fc2_w']
M=np.load('/work/aug_summaries.npz')['means']
target=M[14]
close=M[[12,13,15]].mean(0)
unrelated=M[:12].mean(0)
background=0.75*close+0.25*unrelated

# Spectral attenuation is determined exclusively by the given head weights.
e,Q=np.linalg.eigh(A.T@A)
lam=np.trace(A.T@A)/128
F=(Q*np.sqrt(lam/(np.maximum(e,0)+lam)))@Q.T
direction=F@(target-background)

# Fixed geometric threshold: midpoint, constrained to exclude the origin.
pt=float(direction@target)
pb=float(direction@background)
threshold=max(0.5*(pt+pb),0.25*pt)
assert pt>threshold and threshold>=0

# Weight-only selection of the unit whose output column favors output 2
# over every competing output most strongly.
gaps=np.min(B[2]-B[[0,1,3]],axis=0)
j=int(np.argmax(gaps))
gain=16.0
scale=gain/((B[2,j]-B[3,j])*(pt-threshold))
new_row=scale*direction
new_bias=-scale*threshold

U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((4,129),dtype=np.float64)
U[j,0]=1.0
V[0,:128]=new_row-A[j]
V[0,128]=new_bias-a[j]
np.savez('/work/answer.npz',U=U,V=V)
record=dict(unit=j,lambda_weight=float(lam),target_projection=pt,
            background_projection=pb,threshold=float(threshold),
            scale=float(scale),centroid_margin_boost=gain,
            construction="fixed spectral mean-contrast ReLU row replacement")
with open('/work/design.json','w') as f: json.dump(record,f,indent=2)
print(record)
print('factor shapes',U.shape,V.shape,'max abs',np.abs(U).max(),np.abs(V).max())
print('edit rank',np.linalg.matrix_rank(U@V))
