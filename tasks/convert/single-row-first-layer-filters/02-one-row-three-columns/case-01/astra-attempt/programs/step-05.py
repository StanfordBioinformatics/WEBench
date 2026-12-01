# WHY: Write the target first layer using DC-preserving kernel projection,
# capped metric-norm compensation, and a fixed lost-norm bias correction.
# No images, network outputs, or hidden activations are used.
import numpy as np
S=np.load("/work/source_weights.npz")
M=np.load("/work/calibrated_metric.npz")
w=S["conv1_w"].reshape(32,3,15)
b=S["conv1_b"].copy()
Cl=M["C_luma"]
Cc=M["C_chroma"]
vl=float(M["variance_luma"])
vc=float(M["variance_chroma"])
keep=np.array([6,7,8])
Tl=Cl[np.ix_(keep,keep)]
Tc=Cc[np.ix_(keep,keep)]

def dc_projection(C):
    T=C[np.ix_(keep,keep)]
    P=np.linalg.solve(T,C[keep,:]).T
    q=np.linalg.solve(T,np.ones(3))
    q/=q.sum()
    P+=(1-P.sum(axis=1))[:,None]*q[None,:]
    return P,q
Pl,ql=dc_projection(Cl)
Pc,qc=dc_projection(Cc)

wl=w.mean(axis=1,keepdims=True)
wc=w-wl
u=np.einsum("ocp,pk->ock",wl,Pl)+np.einsum("ocp,pk->ock",wc,Pc)
dc=w.sum(axis=2)
dcl=dc.mean(axis=1,keepdims=True)
baseline=dcl[:,:,None]*ql[None,None,:]+(dc-dcl)[:,:,None]*qc[None,None,:]
detail=u-baseline

def metric_energy(a,L,C):
    lum=a.sum(axis=1)
    chrom=a-a.mean(axis=1,keepdims=True)
    return (vl*np.einsum("op,pq,oq->o",lum,L,lum)
            +vc*np.einsum("ocp,pq,ocq->o",chrom,C,chrom))
Es=metric_energy(w,Cl,Cc)
Ebase=metric_energy(baseline,Tl,Tc)
Edetail=metric_energy(detail,Tl,Tc)
needed=np.sqrt(np.maximum(Es-Ebase,0)/np.maximum(Edetail,1e-20))
gain=np.clip(needed,1.0,1.5)
u=baseline+gain[:,None,None]*detail
# Remove roundoff from the per-colour DC constraint.
u+=(dc-u.sum(axis=2))[:,:,None]/3.0
Et=metric_energy(u,Tl,Tc)
# Fixed analytic heuristic, not calibrated against any network behavior.
bias_offset=0.60*(np.sqrt(np.maximum(Es,0))-np.sqrt(np.maximum(Et,0)))
bt=b+bias_offset

answer_w=np.ascontiguousarray(u.reshape(32,3,1,3),dtype=np.float64)
answer_b=np.ascontiguousarray(bt,dtype=np.float64)
assert answer_w.shape==(32,3,1,3)
assert answer_b.shape==(32,)
assert np.isfinite(answer_w).all() and np.isfinite(answer_b).all()
assert np.max(np.abs(answer_w))<=1e6 and np.max(np.abs(answer_b))<=1e6
np.savez("/work/answer.npz",conv1_w=answer_w,conv1_b=answer_b)

print("Saved /work/answer.npz")
print("DC-sum maximum error",np.max(np.abs(answer_w.sum((2,3))-dc)))
print("Maximum absolute weight/bias",np.max(np.abs(answer_w)),np.max(np.abs(answer_b)))
print("Columns: filter, source metric norm, target metric norm, detail gain, bias offset")
print(np.column_stack([np.arange(32),np.sqrt(Es),np.sqrt(Et),gain,bias_offset]).round(4))
print("Source/target total first-layer coefficient norms",np.linalg.norm(w),np.linalg.norm(answer_w))
print("Arrays",[(k,v.shape,str(v.dtype)) for k,v in dict(conv1_w=answer_w,conv1_b=answer_b).items()])
