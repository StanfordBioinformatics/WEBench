# WHY: Refine weight-only channel diagnostics using specialized downstream rows.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
align=np.load("/work/alignment_diagnostics.npz")
out={}
for p in ["A","B"]:
    df=W[p+"_fc1_w"]-W["base_fc1_w"]
    f=W[p+"_fc1_w"]
    q=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True)
    print("\n",p)
    for rule,s in [("delta",np.linalg.norm(df,axis=1)),("align",align[p+"_f_align_delta"])]:
        for k in [48,64]:
            rows=np.argsort(s)[-k:]
            sal=np.linalg.norm(df[rows],axis=0)
            out[f"{p}_c_{rule}{k}"]=sal
            order=np.argsort(sal)
            print(rule,k,"sorted column update norms",sal[order])
            print("indices",order)
    # Class-weighted outgoing update magnitude, with no signed cancellation.
    sal=np.sqrt(np.sum(df**2 * np.linalg.norm(q,axis=0)[:,None]**2,axis=0))
    out[p+"_c_weighted_delta"]=sal
    print("weighted top64",np.sort(np.argsort(sal)[-64:]))
np.savez("/work/restricted_diagnostics.npz",**out)
