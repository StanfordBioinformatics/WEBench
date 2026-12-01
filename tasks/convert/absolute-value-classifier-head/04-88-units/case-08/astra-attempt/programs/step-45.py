# WHY: Inspect class-contrast importance using source weights and covariance only,
# to assess a contrast-aware analytic width allocation.
import numpy as np
Z=np.load("/work/source_arrays.npz");S=Z["S"];b=Z["b"];A=Z["A"]
st=np.load("/work/statistics.npz");mu=st["mu"];cov=st["cov"]
g=np.load("/work/geometry.npz");T=g["T"];norm=g["norm"];U=g["U"];labels=g["labels"]
dec=np.load("/work/decomposition.npz");aff=dec["aff"];cancel=dec["cancel"]
excluded=set(aff)|{108,124}|set(cancel.ravel())
P=np.eye(12)-np.ones((12,12))/12
H=np.block([[cov+np.outer(mu,mu),mu[:,None]],[mu[None,:],np.ones((1,1))]])
rows=[];cols=[];groups=[]
for lab in np.unique(labels):
    ids=np.flatnonzero(labels==lab)
    if any(int(i) in excluded for i in ids):continue
    if len(ids)==1:
        r=T[ids[0]];co=A[:,ids[0]]/2
    else:
        signs=np.sign(U[ids]@U[ids[0]])
        out=A[:,ids]*norm[ids][None,:]/2
        co=out.sum(axis=1)
        r=co@(out@(U[ids]*signs[:,None]))/(co@co)
    rows.append(r);cols.append(co);groups.append(ids.tolist())
R=np.array(rows);O=np.array(cols).T
second=np.einsum("ij,jk,ik->i",R,H,R)
raw=np.linalg.norm(O,axis=0)*np.sqrt(second)/np.sqrt(12)
contrast=np.linalg.norm(P@O,axis=0)*np.sqrt(second)/np.sqrt(12)
print("smallest contrast-weight bounds: group, full RMS bound, contrast bound, shared fraction")
for i in np.argsort(contrast)[:20]:
    print(groups[i],raw[i],contrast[i],1-(contrast[i]/raw[i])**2)
B=.5*A@S+.5*A[:,aff]@S[aff]-.5*A[:,[108,124]]@S[[108,124]]
ev,Q=np.linalg.eigh(cov);root=(Q*np.sqrt(ev))@Q.T
left,sv,_=np.linalg.svd(B@root,full_matrices=False)
print("affine singular directions: value and shared fraction")
for i in range(12):
    print(i,sv[i],float((left[:,i].sum()/np.sqrt(12))**2))
np.savez("/work/contrast_geometry.npz",R=R,O=O,raw=raw,contrast=contrast,
         groups=np.array([",".join(map(str,gp)) for gp in groups]),B=B,H=H)
