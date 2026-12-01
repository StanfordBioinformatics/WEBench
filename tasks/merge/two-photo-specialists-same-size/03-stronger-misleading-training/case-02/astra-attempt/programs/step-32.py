# WHY: Audit the fixed final file and summarize its recorded diagnostics; no weights or selection criteria are changed.
import numpy as np, hashlib
p1=np.load("/work/pass_1.npz"); p2=np.load("/work/pass_2.npz"); p4=np.load("/work/pass_4.npz")
a=np.load("/work/answer.npz"); masks=np.load("/work/final_weight_masks.npz")
for k in range(1,6):
    for t in ["w","b"]:
        assert np.array_equal(a[f"conv{k}_{t}"],W[f"base_conv{k}_{t}"])
for j,s in enumerate(["A","B"]):
    c=masks[s+"_conv6"]; h=masks[s+"_fc1"]; sl=slice(j*64,(j+1)*64)
    assert np.array_equal(a["conv6_w"][sl],W[s+"_conv6_w"][c])
    assert np.array_equal(a["conv6_b"][sl],W[s+"_conv6_b"][c])
    assert np.array_equal(a["fc1_w"][sl,sl],W[s+"_fc1_w"][np.ix_(h,c)])
    assert np.array_equal(a["fc1_b"][sl],W[s+"_fc1_b"][h])
    assert np.array_equal(a["fc2_w"][j*8:(j+1)*8,sl],W[s+"_fc2_w"][:,h])
    ref=np.concatenate([p1[s+"__outputs"],p2[s+"__outputs"]])
    got=p4["answer__outputs"][:,j*8:(j+1)*8]
    diff=(got-got.mean(1,keepdims=True))-(ref-ref.mean(1,keepdims=True))
    for name,idx in [("gray/noise",slice(0,4)),("procedural",slice(4,12))]:
        agree=np.sum(ref[idx].argmax(1)==got[idx].argmax(1))
        print(s,name,"prediction agreement",int(agree),"/",len(ref[idx]),
              "centered-logit RMS",float(np.sqrt(np.mean(diff[idx]**2))))
    gref=np.concatenate([p1[s+"__pooled"],p2[s+"__pooled"]])[:,c]
    print(s,"copied pooled max absolute difference",float(np.max(np.abs(gref-p4["answer__pooled"][:,sl]))))
assert not np.any(a["attn_q"])
assert not np.any(a["fc1_w"][:64,64:]) and not np.any(a["fc1_w"][64:,:64])
assert not np.any(a["fc2_w"][:8,64:]) and not np.any(a["fc2_w"][8:,:64])
assert all(x.dtype==np.float64 and np.isfinite(x).all() and np.abs(x).max()<=1e6 for x in a.values())
print("Weight-copy and packing audit passed.")
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
