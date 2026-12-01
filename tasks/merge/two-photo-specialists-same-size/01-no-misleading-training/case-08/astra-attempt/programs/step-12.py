# WHY: Compare EXECUTE results for the already-built candidate and verify copied parameter blocks.
import numpy as np
s=np.load("/work/pass_1.npz")
m=np.load("/work/pass_2.npz")
ix=np.load("/work/packing_metadata.npz")
a=np.load("/work/answer.npz")
for t,p in enumerate(("A","B")):
    sl=slice(t*64,(t+1)*64)
    ol=slice(t*8,(t+1)*8)
    ci=ix[p+"_conv6_indices"]; hi=ix[p+"_fc1_indices"]
    y=s[p+"__outputs"]; z=m["answer__outputs"][:,ol]
    diff=z-y
    centered=diff-diff.mean(1,keepdims=True)
    print(p)
    print("conv6 retained max discrepancy",np.max(np.abs(m["answer__conv6"][:,sl]-s[p+"__conv6"][:,ci])))
    print("pooled retained max discrepancy",np.max(np.abs(m["answer__pooled"][:,sl]-s[p+"__pooled"][:,ci])))
    print("fc1 retained max discrepancy",np.max(np.abs(m["answer__fc1"][:,sl]-s[p+"__fc1"][:,hi])))
    print("logit max discrepancy",np.max(np.abs(diff)),"centered RMS",np.sqrt(np.mean(centered**2)))
    print("source argmax",y.argmax(1),"merged argmax",z.argmax(1),"agreements",np.sum(y.argmax(1)==z.argmax(1)),"/8")
    print("per-image max centered discrepancy",np.max(np.abs(centered),axis=1))
    print("copied blocks exact",
          np.array_equal(a["conv6_w"][sl],W[p+"_conv6_w"][ci]),
          np.array_equal(a["fc1_w"][sl,sl],W[p+"_fc1_w"][np.ix_(hi,ci)]),
          np.array_equal(a["fc2_w"][ol,sl],W[p+"_fc2_w"][:,hi]))
