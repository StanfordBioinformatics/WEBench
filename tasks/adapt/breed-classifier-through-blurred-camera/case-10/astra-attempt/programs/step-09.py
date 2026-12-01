# WHY: Final artifact audit: save the chosen analytic design and verify its schema,
# finiteness, coefficient limits, and conservative arithmetic bounds.
import numpy as np
S=np.load("/work/source_weights.npz")
C=np.load("/work/two_layer_regularized.npz")
out={k:np.asarray(C[k],dtype=np.float64) for k in S.files}
assert len(out)==17
for k,v in out.items():
    assert v.shape==S[k].shape
    assert np.isfinite(v).all()
    assert np.max(np.abs(v))<=1e6
np.savez("/work/answer.npz",**out)
print("Changed arrays:",[k for k in out if not np.array_equal(out[k],S[k])])
print("Array count:",len(out))
print("Largest absolute coefficient:",max(np.max(np.abs(v)) for v in out.values()))

# Absolute per-channel bounds over the entire input box |x| <= 100.
# These are domain bounds, not network evaluations at any input.
u=np.full(3,100.,dtype=np.float64)
for j in (1,2,3):
    w=out[f"conv{j}_w"]
    u=np.einsum("oihw,i->o",np.abs(w),u)+np.abs(out[f"conv{j}_b"])
    print("conv",j,"absolute bound",u.max())
w=out["conv4_w"]
v=np.empty(96)
for o in range(96):
    group=o//24
    v[o]=(np.abs(w[o]).sum((1,2))*u[group*24:(group+1)*24]).sum()+abs(out["conv4_b"][o])
u=u+v
for j in (5,6):
    u=np.einsum("oihw,i->o",np.abs(out[f"conv{j}_w"]),u)+np.abs(out[f"conv{j}_b"])
attention_score_bound=np.abs(out["attn_q"])@u
# Attention is a convex combination of the position-wise features.
u=np.abs(out["fc1_w"])@u+np.abs(out["fc1_b"])
u=np.abs(out["fc2_w"])@u+np.abs(out["fc2_b"])
print("Attention score absolute bound:",attention_score_bound)
print("Logit absolute bound:",u.max())
print("Saved /work/answer.npz")
