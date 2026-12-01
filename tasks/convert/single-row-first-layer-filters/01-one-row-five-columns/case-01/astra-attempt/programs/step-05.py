# WHY: Derive DC-constrained centre-row projections and norm-preserving corrections entirely in kernel space.
import numpy as np
d=np.load("/work/source_weights.npz")
m=np.load("/work/kernel_metric.npz")
w=d["conv1_w"]
Q,C,ce=m["Q"],m["C"],m["ce"]
coords=m["coords"]
line=np.flatnonzero(coords[:,0]==0)
A=C[np.ix_(line,line)]
B=C[:,line]
wf=np.einsum("ac,ocuv->oauv",Q,w).reshape(32,3,15)
dc=wf.sum(axis=2)
one=np.ones(5)
ainvone=np.linalg.solve(A,one)
dcshape=ainvone/(one@ainvone)
base=dc[:,:,None]*dcshape
uncon=np.einsum("oai,ij->oaj",wf,B@np.linalg.inv(A))
proj=uncon+(dc-uncon.sum(axis=2))[:,:,None]*dcshape
resid=proj-base
def norm2(t,M):
    return np.einsum("oai,ij,oaj,a->o",t,M,t,ce)
srcnorm=norm2(wf,C)
basenorm=norm2(base,A)
resnorm=norm2(resid,A)
scale=np.sqrt(np.maximum(srcnorm-basenorm,0)/np.maximum(resnorm,1e-30))
target=base+scale[:,None,None]*resid
rows=wf.reshape(32,3,3,5).sum(axis=2)
print("DC profile",np.round(dcshape,5))
print("filter: row-norm ratio, projected-norm ratio, AC gain, row cosine, final cosine")
for i in range(32):
    a=wf[i]
    def cosine(t):
        dot=np.einsum("ai,ij,aj,a",a,B,t,ce)
        return dot/np.sqrt(srcnorm[i]*np.einsum("ai,ij,aj,a",t,A,t,ce))
    print(i,*[round(float(x),4) for x in (
        np.sqrt(norm2(rows,A)[i]/srcnorm[i]),
        np.sqrt(norm2(proj,A)[i]/srcnorm[i]),
        scale[i],cosine(rows[i]),cosine(target[i]))])
print("infeasible norm constraints",np.flatnonzero(srcnorm<basenorm))
out=np.einsum("ac,oav->ocv",Q,target)[:,:,None,:]
print("final max absolute coefficient",np.max(np.abs(out)))
print("DC preservation max error",np.max(np.abs(out.sum(axis=(2,3))-w.sum(axis=(2,3)))))
print("full metric norm ratio",np.sqrt(norm2(target,A)/srcnorm))
np.savez("/work/projected_norm_candidate.npz",conv1_w=out.astype(np.float64),conv1_b=d["conv1_b"].copy())
np.savez("/work/projection_details.npz",base=base,proj=proj,target=target,scale=scale,
         srcnorm=srcnorm,basenorm=basenorm,resnorm=resnorm)
