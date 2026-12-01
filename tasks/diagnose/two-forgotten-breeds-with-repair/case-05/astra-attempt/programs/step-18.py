# WHY: Finalize the chosen analytic repair and check schema, edit locality, and whole-domain numerical bounds.
import numpy as np
from shutil import copyfile
copyfile("/work/candidate_cap_0p5.npz","/work/answer.npz")
z=np.load("/work/original.npz")
a=np.load("/work/answer.npz")
assert set(a.files)=={"mask","fc2_w","fc2_b"}
for k,shape in [("mask",(12,)),("fc2_w",(12,128)),("fc2_b",(12,))]:
    assert a[k].shape==shape and a[k].dtype==np.float64
    assert np.isfinite(a[k]).all()
assert np.array_equal(a["mask"],np.array([1.,1.]+[0.]*10))
assert np.array_equal(a["fc2_w"][2:],z["fc2_w"][2:])
assert np.array_equal(a["fc2_b"][2:],z["fc2_b"][2:])
print("mask",a["mask"])
print("bias edits",a["fc2_b"]-z["fc2_b"])
print("weight-row edit norms",np.linalg.norm(a["fc2_w"]-z["fc2_w"],axis=1))
# Interval upper bounds over the ENTIRE input box, not activations at any input.
u=100*np.ones(3)
u=np.maximum(0,z["conv1_b"]+np.abs(z["conv1_w"]).sum(axis=(2,3))@u)
u*=1.001
for k in [2,3]:
    u=np.maximum(0,z[f"conv{k}_b"]+np.maximum(z[f"conv{k}_w"],0).sum(axis=(2,3))@u)*1.001
u4=np.empty(96)
for gr in range(4):
    sl=slice(24*gr,24*(gr+1))
    u4[sl]=np.maximum(0,u[sl]+z["conv4_b"][sl]+
        np.maximum(z["conv4_w"][sl],0).sum(axis=(2,3))@u[sl])*1.001
u=u4
for k in [5,6]:
    u=np.maximum(0,z[f"conv{k}_b"]+np.maximum(z[f"conv{k}_w"],0).sum(axis=(2,3))@u)*1.001
attention_score_bound=np.abs(z["attn_q"])@u
# Attention pooling is a convex combination, so its channel bounds are unchanged.
hbound=np.maximum(0,z["fc1_b"]+np.maximum(z["fc1_w"],0)@u)*1.001
lo=a["fc2_b"]+np.minimum(a["fc2_w"],0)@hbound
hi=a["fc2_b"]+np.maximum(a["fc2_w"],0)@hbound
print("whole-domain attention-score absolute bound",float(attention_score_bound))
print("whole-domain logit absolute bound",float(np.max(np.maximum(abs(lo),abs(hi)))*1.001))
print("Saved /work/answer.npz; no photograph or EXECUTE accuracy tests were run.")
