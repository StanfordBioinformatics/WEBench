# WHY: Compare already-returned diagnostics and verify exact weight copying; do not fit or modify the candidate.
import numpy as np
r=np.load("/work/pass_1.npz")
s=np.load("/work/pass_2.npz")
m=np.load("/work/packing_metadata.npz")
a=np.load("/work/answer.npz")
for t,p in enumerate(["A","B"]):
    c=m[p+"_conv6_indices"]; h=m[p+"_fc1_indices"]
    dst=np.arange(64*t,64*(t+1))
    out=np.arange(8*t,8*(t+1))
    assert np.array_equal(a["conv6_w"][dst],W[p+"_conv6_w"][c])
    assert np.array_equal(a["conv6_b"][dst],W[p+"_conv6_b"][c])
    assert np.array_equal(a["fc1_w"][np.ix_(dst,dst)],W[p+"_fc1_w"][np.ix_(h,c)])
    assert np.array_equal(a["fc1_b"][dst],W[p+"_fc1_b"][h])
    assert np.array_equal(a["fc2_w"][np.ix_(out,dst)],W[p+"_fc2_w"][:,h])
    assert np.array_equal(a["fc2_b"][out],W[p+"_fc2_b"])
    x=r[p+"__outputs"]
    y=s["answer__outputs"][:,out]
    dx=(y-y.mean(1,keepdims=True))-(x-x.mean(1,keepdims=True))
    print(p,"specialist argmax",np.argmax(x,axis=1),"merged argmax",np.argmax(y,axis=1))
    print(p,"centered-logit max absolute differences per probe",np.max(np.abs(dx),axis=1))
    print(p,"centered-logit RMSE",float(np.sqrt(np.mean(dx**2))))
    print(p,"copied pooled features max difference",
          float(np.max(np.abs(s["answer__pooled"][:,dst]-r[p+"__pooled"][:,c]))))
    print(p,"retained fc1 max difference",
          float(np.max(np.abs(s["answer__fc1"][:,dst]-r[p+"__fc1"][:,h]))))
    dropc=np.setdiff1d(np.arange(128),c)
    droph=np.setdiff1d(np.arange(128),h)
    print(p,"discarded pooled activation L1 per probe",r[p+"__pooled"][:,dropc].sum(1))
    print(p,"discarded fc1 activation L1 per probe",r[p+"__fc1"][:,droph].sum(1))
for k in a.files:
    if k not in ["conv6_w","conv6_b","fc1_w","fc1_b","fc2_w","fc2_b"]:
        assert np.array_equal(a[k],W["base_"+k])
print("Exact source-copy and shared-trunk checks passed. Candidate was not modified.")
