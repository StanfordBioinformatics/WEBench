# WHY: Construct a DC-preserving projection with separate algebraic norm
# corrections for luminance/chrominance and odd/even spatial components.
# Every quantity is computed from the supplied weights and the fitted metric.
import numpy as np
a=np.load("/work/metric_analysis.npz")
pa=np.load("/work/projection_analysis.npz")
par=np.load("/work/parity_analysis.npz")
w=np.asarray(W["conv1_w"],float).reshape(32,3,15)
q=pa["projected"];base=pa["dc_base"]
Q=par["source_metric"];Qt=pa["metric"]
def energy(k,M):
    f=k.reshape(32,-1)
    return np.einsum("oi,ij,oj->o",f,M,f)
def luma(k):
    return np.repeat(k.mean(1,keepdims=True),3,axis=1)
out=base.copy()
gains=[]
for name,ws,qt,bs in [
    ("luminance",luma(w),luma(q),luma(base)),
    ("chrominance",w-luma(w),q-luma(q),base-luma(base))
]:
    wo=(ws-ws[:,:,::-1])/2
    we=(ws+ws[:,:,::-1])/2
    qo=(qt-qt[:,:,::-1])/2
    qe=(qt+qt[:,:,::-1])/2-bs
    so=energy(wo,Q); se=energy(we,Q)
    to=energy(qo,Qt); te=energy(qe,Qt); eb=energy(bs,Qt)
    go=np.sqrt(so/np.maximum(to,1e-20))
    # If fixed DC alone exceeds source even energy, retain the original projection.
    ge=np.sqrt(np.maximum(se-eb,0)/np.maximum(te,1e-20))
    ge=np.maximum(1.,ge)
    out+=go[:,None,None]*qo+ge[:,None,None]*qe
    gains.extend([go,ge])
    print(name,"odd gains",np.round(go,2))
    print(name,"even AC gains",np.round(ge,2))
print("source norms",np.round(np.sqrt(energy(w,Q)),3))
print("converted norms",np.round(np.sqrt(energy(out,Qt)),3))
print("RGB-summed converted kernels",np.round(out.sum(1),3))
print("max coefficient",np.max(np.abs(out)))
print("DC conservation error",np.max(np.abs(out.sum(2)-w.sum(2))))
np.savez("/work/block_analysis.npz",candidate=out,gains=np.stack(gains))
