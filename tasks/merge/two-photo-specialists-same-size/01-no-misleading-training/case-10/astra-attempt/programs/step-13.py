# WHY: Compare already-returned EXECUTE results for the fixed candidate; no network is run and no weights are fitted.
import numpy as np
src=np.load("/work/pass_1.npz")
cand=np.load("/work/pass_2.npz")
plan=np.load("/work/final_packing_plan.npz")
np.set_printoptions(precision=6,suppress=True)
for k,s in enumerate(("A","B")):
    ci=plan[s+"_conv6_indices"].astype(int)
    hi=plan[s+"_fc1_indices"].astype(int)
    sl=slice(64*k,64*(k+1))
    outs=cand["answer__outputs"][:,8*k:8*(k+1)]
    target=src[s+"__outputs"]
    diff=outs-target
    centered=diff-diff.mean(1,keepdims=True)
    print(s,"output differences",diff)
    print(s,"output RMS",np.sqrt(np.mean(diff**2)),"max",np.max(np.abs(diff)),
          "centered RMS",np.sqrt(np.mean(centered**2)),
          "argmax agreement",np.mean(outs.argmax(1)==target.argmax(1)))
    print(s,"source argmax",target.argmax(1),"candidate argmax",outs.argmax(1))
    for name,ix in (("conv6",ci),("pooled",ci),("fc1",hi)):
        a=cand["answer__"+name][:,sl]
        b=src[s+"__"+name][:,ix]
        print(s,name,"retained max discrepancy",np.max(np.abs(a-b)),
              "RMS",np.sqrt(np.mean((a-b)**2)))
    for name,ix in (("pooled",ci),("fc1",hi)):
        omitted=np.setdiff1d(np.arange(128),ix)
        a=src[s+"__"+name][:,omitted]
        print(s,name,"omitted max",np.max(a),"omitted total",np.sum(a),
              "source total",np.sum(src[s+"__"+name]))
