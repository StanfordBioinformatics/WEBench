# WHY: Audit the already-built candidate using returned EXECUTE arrays only.
# This code does not choose or modify any weights.
import numpy as np
src=np.load("/work/pass_1.npz")
dst=np.load("/work/pass_2.npz")
meta=np.load("/work/packing.npz")
for branch,p in enumerate(("A","B")):
    c=meta[p+"_conv_indices"]; h=meta[p+"_fc_indices"]
    s=slice(64*branch,64*(branch+1)); r=slice(8*branch,8*(branch+1))
    print(p)
    print("retained conv6 max absolute discrepancy",
          np.max(np.abs(src[p+"__conv6"][:,c]-dst["answer__conv6"][:,s])))
    print("retained fc1 max absolute discrepancy",
          np.max(np.abs(src[p+"__fc1"][:,h]-dst["answer__fc1"][:,s])))
    a=src[p+"__outputs"]; b=dst["answer__outputs"][:,r]
    err=(b-b.mean(axis=1,keepdims=True))-(a-a.mean(axis=1,keepdims=True))
    print("centered logit errors RMS by input",np.sqrt(np.mean(err**2,axis=1)))
    print("centered logit errors maximum by input",np.max(np.abs(err),axis=1))
    print("source argmax",a.argmax(axis=1),"candidate argmax",b.argmax(axis=1))
    removed_c=np.setdiff1d(np.arange(128),c)
    removed_h=np.setdiff1d(np.arange(128),h)
    print("omitted pooled feature sums by input",src[p+"__pooled"][:,removed_c].sum(axis=1))
    print("omitted fc1 activation sums by input",src[p+"__fc1"][:,removed_h].sum(axis=1))
ans=np.load("/work/answer.npz")
print("trunk unchanged",all(np.array_equal(ans[k],W["base_"+k])
      for k in ans.files if k.startswith(("conv1_","conv2_","conv3_","conv4_","conv5_"))))
print("largest submitted absolute weight",max(np.max(np.abs(ans[k])) for k in ans.files))
