# WHY: Analyze weight-only norm restoration, preserving per-channel kernel sums.
import sys
sys.path.insert(0,"/work")
from kernel_design import *
w=np.asarray(W["conv1_w"]).reshape(32,3,15)
v=np.asarray(W["conv2_w"])
importance=np.sum(v*v,axis=(0,2,3))
for alpha in (2.2,2.3,2.4):
    K=metric(alpha)
    P,z=project(K)
    A=K[np.ix_(KEEP,KEEP)]
    q=w@P.T
    dc=w.sum(axis=2)[:,:,None]*z[None,None,:]
    contrast=q-dc
    es=color_energy(w,K)
    eq=color_energy(q,A)
    ed=color_energy(dc,A)
    er=color_energy(contrast,A)
    gain=np.sqrt(np.maximum(es-ed,0)/np.maximum(er,1e-12))
    # If source norm is below the compact-support minimum, keep the projection.
    gain=np.where(es>ed,gain,1.0)
    out=dc+gain[:,None,None]*contrast
    emb=np.zeros_like(w); emb[:,:,KEEP]=out
    error=color_energy(w-emb,K)
    print("\nalpha =",alpha)
    print("contrast gains:",np.round(gain,3))
    print("channels below fixed-sum minimum:",np.flatnonzero(es<=ed))
    print("metric relative error before/after:",
          round(np.sum(color_energy(w-np.einsum('oci,ij->ocj',q,np.eye(15)[KEEP]),K))/es.sum(),4),
          round(error.sum()/es.sum(),4))
    print("outgoing-weight-weighted relative error:",round(np.sum(error*importance)/np.sum(es*importance),4))
    print("max RGB sum discrepancy:",np.max(np.abs(out.sum(2)-w.sum(2))))
    print("filter 28, RGB-summed compact weights:\n",np.round(out[28].sum(0).reshape(3,3),3))
    print("restored/source metric norm ratios:",np.round(np.sqrt(color_energy(out,A)/es),3))
