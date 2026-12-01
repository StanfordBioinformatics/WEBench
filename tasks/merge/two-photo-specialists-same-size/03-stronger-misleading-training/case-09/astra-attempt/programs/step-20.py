# WHY: Analyze completed EXECUTE runs and algebraic copy checks; do not fit or modify the candidate.
import numpy as np
a=np.load("/work/pass_1.npz")
b=np.load("/work/pass_2.npz")
p=np.load("/work/geometric_partitions.npz")
ans=np.load("/work/answer.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for si,s in enumerate(("A","B")):
    src=a[s+"__outputs"]
    dst=b["answer__outputs"][:,8*si:8*(si+1)]
    sc=src-src.mean(1,keepdims=True)
    dc=dst-dst.mean(1,keepdims=True)
    err=dc-sc
    print("\n",s,"source predictions",src.argmax(1),"candidate predictions",dst.argmax(1))
    print("centered-logit error\n",err)
    print("centered-logit RMSE",np.sqrt(np.mean(err**2)),"maxabs",np.max(np.abs(err)))
    cf=p[s+"_conv6_free"];hf=p[s+"_fc1_free"]
    f_error=b["answer__conv6"][:,48*si:48*(si+1)]-a[s+"__conv6"][:,cf]
    h_error=b["answer__fc1"][:,56*si:56*(si+1)]-a[s+"__fc1"][:,hf]
    print("retained conv6 max difference",np.max(np.abs(f_error)))
    print("retained fc1 RMSE",np.sqrt(np.mean(h_error**2)),"maxabs",np.max(np.abs(h_error)))
    print("folded-positive conv6 nonpositive fraction",np.mean(a[s+"__conv6"][:,p[s+"_conv6_pos"]]==0))
    print("folded-negative conv6 positive fraction",np.mean(a[s+"__conv6"][:,p[s+"_conv6_neg"]]>0))
    print("folded-positive fc1 nonpositive fraction",np.mean(a[s+"__fc1"][:,p[s+"_fc1_pos"]]==0))
    print("folded-negative fc1 positive fraction",np.mean(a[s+"__fc1"][:,p[s+"_fc1_neg"]]>0))
print("\nShared prefix exact",all(np.array_equal(ans[f"conv{i}_{t}"],W[f"base_conv{i}_{t}"]) for i in range(1,6) for t in ("w","b")))
print("All answer tensors finite float64",all(ans[k].dtype==np.float64 and np.all(np.isfinite(ans[k])) for k in ans.files))
