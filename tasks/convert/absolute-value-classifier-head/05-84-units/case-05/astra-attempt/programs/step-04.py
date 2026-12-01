# WHY: Construct the stated 84-unit design from weight tensors, covariance-weighted decompositions, and exact box bounds.
import numpy as np
z=np.load('/work/inspection.npz'); ds=np.load('/work/design_stats.npz')
S,b,A,c,mu,cov,lo,hi=[z[k] for k in ['S','b','A','c','mu','cov','lo','hi']]
B=z['B']; labels=np.load('/work/groups.npz')['labels']
regular=ds['regular']; M=ds['M']; L=ds['L']; T=ds['T']
vs=[]; cs=[]; members=[]; bounds=[]
for lab in np.unique(labels[regular]):
    g=regular[labels[regular]==lab]
    signs=np.sign(B[g]@B[g[0]])
    if len(g)==1:
        v=B[g[0]].copy()
        coeff=.5*A[:,g[0]].copy()
    else:
        G=.5*(A[:,g]*signs[None,:])@B[g]
        left,sv,right=np.linalg.svd(G@T,full_matrices=False)
        raw=np.linalg.solve(T.T,right[0])
        if raw@B[g[0]]<0:
            raw=-raw; left[:,0]=-left[:,0]
        norm=np.linalg.norm(raw)
        v=raw/norm
        coeff=left[:,0]*sv[0]*norm
    vs.append(v); cs.append(coeff); members.append(g.tolist())
    vt=v@T
    scales=(B[g]@T)@vt/(vt@vt)
    remainder=(B[g]-scales[:,None]*v)@T
    bound=.5*np.sum(np.linalg.norm(A[:,g],axis=0)*np.linalg.norm(remainder,axis=1))
    bound+=np.linalg.norm(.5*A[:,g]@np.abs(scales)-coeff)*np.linalg.norm(vt)
    bounds.append(bound/np.sqrt(12))
vs=np.array(vs); cs=np.array(cs).T
left,sv,right=np.linalg.svd(M[:,:128]@L,full_matrices=False)
P=left[:,:10]
F=P.T@M[:,:128]
minbox=np.maximum(F,0)@lo+np.minimum(F,0)@hi
shift=1-minbox
Mr=P@F
e=c+M[:,128]+(M[:,:128]-Mr)@mu-P@shift
V=np.vstack([vs[:,:128],F])
d=np.r_[vs[:,128],shift]
C=np.column_stack([cs,P])
assert V.shape==(84,128) and d.shape==(84,) and C.shape==(12,84) and e.shape==(12,)
for a in (V,d,C,e):
    assert a.dtype==np.float64 and np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e12
np.savez('/work/answer.npz',V=V,d=d,C=C,e=e)
np.savez('/work/construction.npz',kink_rows=vs,kink_C=cs,affine=M,affine_projection=Mr,
         affine_singular_values=sv,merge_bounds=np.array(bounds))
print("Saved /work/answer.npz")
print("Nonlinear units:",len(vs),"affine units:",len(F))
print("Affine units' minimum box preactivation:",np.min(minbox+shift))
print("Sum of conservative merge RMS bounds:",sum(bounds))
print("Affine rank-truncation RMS:",np.linalg.norm(sv[10:])/np.sqrt(12))
print("Maximum magnitudes:",{k:float(np.max(np.abs(v))) for k,v in dict(V=V,d=d,C=C,e=e).items()})
print("Affine residual mean preservation error:",np.linalg.norm(M[:,:128]@mu+M[:,128]-(Mr@mu+e+P@shift-c)))
np.save('/work/eval_inputs_00.npy',np.load('/work/calibration.npy')[:8])
