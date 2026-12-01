# WHY: Evaluate only saved EXECUTE results and verify the unchanged weight-only construction.
import numpy as np, hashlib
r3=np.load("/work/pass_3.npz"); r4=np.load("/work/pass_4.npz")
m=np.load("/work/pass_5.npz")
idx=np.load("/work/packing_metadata.npz")
a=np.load("/work/answer.npz")
for t,p in enumerate(("A","B")):
    src=np.concatenate([r3[p+"__outputs"],r4[p+"__outputs"]],axis=0)
    dst=m["answer__outputs"][:,8*t:8*(t+1)]
    e=dst-src; e-=e.mean(1,keepdims=True)
    print(p,"argmax agreements",np.sum(src.argmax(1)==dst.argmax(1)),"/16")
    print("centered logit RMS",np.sqrt(np.mean(e*e)),"max abs",np.max(np.abs(e)))
    print("per-image max discrepancy",np.round(np.max(np.abs(e),axis=1),6))
    g=np.concatenate([r3[p+"__pooled"],r4[p+"__pooled"]],axis=0)
    h=np.concatenate([r3[p+"__fc1"],r4[p+"__fc1"]],axis=0)
    ci=idx[p+"_conv6_indices"]; hi=idx[p+"_fc1_indices"]
    dropped_c=np.setdiff1d(np.arange(128),ci)
    dropped_h=np.setdiff1d(np.arange(128),hi)
    print("omitted conv6 pooled max",g[:,dropped_c].max(),"omitted fc1 max",h[:,dropped_h].max())
    print("retained pooled max discrepancy",np.max(np.abs(m["answer__pooled"][:,64*t:64*(t+1)]-g[:,ci])))
    assert np.array_equal(a["conv6_w"][64*t:64*(t+1)], W[p+"_conv6_w"][ci])
    assert np.array_equal(a["fc1_w"][64*t:64*(t+1),64*t:64*(t+1)], W[p+"_fc1_w"][np.ix_(hi,ci)])
for k in ("conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b","conv4_w","conv4_b","conv5_w","conv5_b","attn_q"):
    assert np.array_equal(a[k],W["base_"+k])
assert np.all(a["fc1_w"][:64,64:]==0) and np.all(a["fc1_w"][64:,:64]==0)
assert np.all(a["fc2_w"][:8,64:]==0) and np.all(a["fc2_w"][8:,:64]==0)
assert all(a[k].dtype==np.float64 and np.isfinite(a[k]).all() and np.max(np.abs(a[k]))<=1e6 for k in a.files)
print("Shared trunk and branch isolation verified.")
print("answer SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
