# WHY: Finalize the weight-only repair, factor the first-layer delta at rank 12, and verify the submission tensors.
exec(open('/work/repair.py').read())
M,P=finalbuild(.80)
A=M[:,:128];B=P[:,:128].copy()
# Small shrinkage calibration combining raw, adjacent-layer-aligned, and
# incoming-degree-weighted readout levels. Cap it to protect the retained labels.
G=centered(A)@uc[:,:14]; ph=G@np.linalg.pinv(G)
w=np.linalg.norm(A@uc[:,:14],axis=1)*expit(.6*st(A.mean(1))); w/=w.sum()
mu=B@w
L=.45*(B.mean(1)+.85*B.std(1))+.30*(B.mean(1)+.85*(B@ph).std(1))+.25*(mu+.85*np.sqrt((B-mu[:,None])**2@w))
adj=np.clip(.50*(L[good].mean()-L[src]),-.001,.0025)
B[src]+=adj[:,None]
D2=np.c_[B-B0,P[:,-1]-b20]
D1=M-np.c_[A0,b10]
u,s,v=np.linalg.svd(D1,full_matrices=False)
arr=dict(U1=(u[:,:12]*s[:12]).copy(),V1=v[:12].copy(),U2=np.eye(12,dtype=np.float64),V2=D2.copy())
for k,val in arr.items():
 assert val.dtype==np.float64 and np.all(np.isfinite(val)) and np.max(np.abs(val))<1e6
assert np.max(np.abs(arr['U1']@arr['V1']-D1))<1e-12
assert np.all(D2[good]==0)
assert np.min(D2[src,:128])>=0
np.savez('/work/answer.npz',**arr)
print('Final source calibrations:',adj)
print('First factor product max error:',np.max(np.abs(arr['U1']@arr['V1']-D1)))
print('Unaffected direct readout edit max:',np.max(np.abs(D2[good])))
print('Saved shapes, maximal magnitudes:',[(k,v.shape,np.max(np.abs(v))) for k,v in arr.items()])
