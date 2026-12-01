# WHY: Summarize fixed-candidate diagnostics and validate the saved tensors without changing them.
import numpy as np
z=np.load("/work/pass_4.npz")
for g,p in enumerate(["A","B"]):
    r=z[p+"__outputs"];c=z["answer__outputs"][:,8*g:8*g+8]
    diff=(c-c.mean(1,keepdims=True))-(r-r.mean(1,keepdims=True))
    print(p,"independent probe argmax agreement",int(np.sum(r.argmax(1)==c.argmax(1))),"/",len(r),
          "centered logit RMS error",float(np.sqrt(np.mean(diff**2))))
a=np.load("/work/answer.npz")
expected={k[5:]:v.shape for k,v in W.items() if k.startswith("base_")}
expected["fc2_w"]=(16,128);expected["fc2_b"]=(16,)
assert set(a.files)==set(expected)
for k,shape in expected.items():
    assert a[k].shape==shape and a[k].dtype==np.float64
    assert np.isfinite(a[k]).all() and np.abs(a[k]).max()<=1e6
for k in expected:
    if k.startswith(("conv1_","conv2_","conv3_","conv4_","conv5_")) or k=="attn_q":
        assert np.array_equal(a[k],W["base_"+k])
print("Schema, finiteness, magnitude, and shared-trunk identity checks passed.")
