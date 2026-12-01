# WHY: Finalize the weight-only candidate and bound its arithmetic over the
# entire stated input box. Interval bounds are not network evaluations.
import numpy as np, json, shutil
src=np.load("/work/hybrid_selected.npz")
shapes={
    "c1_w":(16,3,5,5),"c1_b":(16,),
    "c2_w":(32,16,3,3),"c2_b":(32,),
    "c3_w":(48,32,3,3),"c3_b":(48,),
    "c4_w":(64,48,3,3),"c4_b":(64,),
    "fc_w":(10,64),"fc_b":(10,)
}
assert set(src.files)==set(shapes)
answer={k:np.asarray(src[k],dtype=np.float64) for k in shapes}
for k,a in answer.items():
    assert a.shape==shapes[k] and np.isfinite(a).all()
assert sum(a.size for a in answer.values())==48090
np.savez("/work/answer.npz",**answer)

# Conservative channelwise upper bounds, including an outward rounding margin.
upper=np.full(3,100.0)
bounds=[]
for layer in range(1,5):
    w=answer[f"c{layer}_w"].astype(np.float32).astype(np.float64)
    b=answer[f"c{layer}_b"].astype(np.float32).astype(np.float64)
    if layer==1:
        u=np.einsum("oihw,i->o",np.abs(w),upper)+np.abs(b)
    else:
        u=np.einsum("oihw,i->o",np.maximum(w,0),upper)+np.abs(b)
    upper=np.maximum(u,0)*1.001+1e-6
    bounds.append(float(upper.max()))
fw=answer["fc_w"].astype(np.float32).astype(np.float64)
fb=answer["fc_b"].astype(np.float32).astype(np.float64)
logit_bound=(np.abs(fw)@upper+np.abs(fb))*1.001+1e-6
assert np.max(logit_bound)<np.finfo(np.float32).max/100
print("parameters:",sum(a.size for a in answer.values()))
print("all stored arrays float64:",all(a.dtype==np.float64 for a in answer.values()))
print("all stored values finite:",all(np.isfinite(a).all() for a in answer.values()))
print("conservative hidden upper bounds:",bounds)
print("conservative absolute logit bounds:",logit_bound.tolist())
print("prediction tests run: none")
