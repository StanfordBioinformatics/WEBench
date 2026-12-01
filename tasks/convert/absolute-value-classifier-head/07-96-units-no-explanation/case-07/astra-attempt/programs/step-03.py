# WHY: Construct candidates algebraically from weight alignments and ellipsoidal sign bounds derived from permitted summary statistics; no behavior is evaluated or fitted.
import numpy as np
from scipy.sparse.csgraph import connected_components
z=np.load("/work/source_arrays.npz"); st=np.load("/work/data_summary.npz")
S=z["src_W"]; b=z["src_b"]; A=z["src_A"]; c=z["src_c"]
lo=z["box_lo"]; hi=z["box_hi"]; mu=st["mean"]; cov=st["cov"]
P=np.column_stack([S,b]); norms=np.linalg.norm(P,axis=1); Q=P/norms[:,None]
cos=Q@Q.T
dist=np.sqrt(np.maximum(0,2-2*np.abs(cos)))
ng,lab=connected_components(dist<0.03,directed=False)
groups=[np.flatnonzero(lab==k) for k in range(ng)]
G=np.zeros((129,129)); G[:128,:128]=cov+np.outer(mu,mu)
G[:128,128]=mu; G[128,:128]=mu; G[128,128]=1
terms=[]; cancelled=[]; approximation_bounds=[]
for inds in groups:
    if len(inds)==1:
        i=int(inds[0]); terms.append((inds,P[i].copy(),A[:,i]/2))
        continue
    assert len(inds)==2
    signs=np.sign(cos[inds[0],inds])
    aligned=Q[inds]*signs[:,None]
    coeff=A[:,inds]*norms[inds][None,:]/2
    aw=np.linalg.norm(coeff,axis=0)
    pbar=(aw[:,None]*aligned).sum(axis=0)/aw.sum()
    out=coeff.sum(axis=1)
    cancelratio=np.linalg.norm(out)/aw.sum()
    residual=aligned-pbar
    err=sum(aw[t]*np.sqrt(max(0,residual[t]@G@residual[t])) for t in range(len(inds)))
    if cancelratio<0.03:
        cancelled.append(inds.tolist())
        err+=np.linalg.norm(out)*np.sqrt(max(0,pbar@G@pbar))
        print("Cancel pair:",inds.tolist(),"coefficient ratio",cancelratio,"moment-based Lipschitz bound",err/np.sqrt(12))
    else:
        terms.append((inds,pbar,out))
        print("Merge pair:",inds.tolist(),"moment-based Lipschitz bound",err/np.sqrt(12))
    approximation_bounds.append(err/np.sqrt(12))
m=S@mu+b; sd=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",S,cov,S)))
single=np.array([int(t[0][0]) for t in terms if len(t[0])==1])
eligible=single[np.abs(m[single])/sd[single]>2]
pos=eligible[m[eligible]>0]
folds={"positive":pos[np.argsort(-m[pos]/sd[pos])[:11]]}
for radius,name in [(4.0,"radius4"),(6.0,"radius6")]:
    bound=np.linalg.norm(A[:,eligible],axis=0)*np.maximum(0,radius*sd[eligible]-np.abs(m[eligible]))
    order=np.lexsort((-np.abs(m[eligible])/sd[eligible],bound))
    folds[name]=eligible[order[:11]]
print("Nonlinear terms before folding:",len(terms))
print("Sum of per-pair moment Lipschitz bounds:",sum(approximation_bounds))
print("Eligible units (i, mean/std, ellipsoid-R4 correction bound):")
for i in eligible:
    print(i, m[i]/sd[i], np.linalg.norm(A[:,i])*max(0,4*sd[i]-abs(m[i]))/np.sqrt(12))
metadata={}
for name,fold in folds.items():
    L=A@S/2; k=c+A@b/2
    for i in fold:
        sign=np.sign(m[i])
        L+=sign*np.outer(A[:,i],S[i])/2
        k+=sign*A[:,i]*b[i]/2
    kept=[t for t in terms if not (len(t[0])==1 and t[0][0] in fold)]
    assert len(kept)==84
    V=np.zeros((96,128)); d=np.zeros(96); C=np.zeros((12,96))
    for t,(_,p,a) in enumerate(kept):
        V[t]=p[:128]; d[t]=p[128]; C[:,t]=a
    linear_lower=np.maximum(L,0)@lo+np.minimum(L,0)@hi
    shifts=np.maximum(1.0,1.0-linear_lower)
    V[84:]=L; d[84:]=shifts; C[:,84:]=np.eye(12)
    e=k-shifts
    path=f"/work/candidate_{name}.npz"
    np.savez(path,V=V,d=d,C=C,e=e)
    metadata[name]={"fold":fold.tolist(),"path":path}
    print(name,"folds",fold.tolist(),"affine carrier minimum",np.min(linear_lower+shifts),
          "largest parameter",max(np.max(np.abs(x)) for x in [V,d,C,e]))
import json
with open("/work/design_metadata.json","w") as f: json.dump(metadata,f)
# Prepare supplied inputs without evaluating a network.
for batch in range(50):
    np.save(f"/work/batch_{batch:02d}.npy",z["calibration"][4*batch:4*batch+4])
