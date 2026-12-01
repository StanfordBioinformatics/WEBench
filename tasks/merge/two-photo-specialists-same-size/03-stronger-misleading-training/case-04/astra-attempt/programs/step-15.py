# WHY: Compare saved EXECUTE results for the already-built candidate; no weights are changed.
import numpy as np
p=np.load("/work/pass_1.npz"); q=np.load("/work/pass_2.npz"); m=np.load("/work/final_masks.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=160)
def center(x):
    return x-x.mean(axis=1,keepdims=True)
for n,s in enumerate(["A","B"]):
    ref=p[s+"__outputs"]
    merged=q["answer__outputs"][:,n*8:(n+1)*8]
    pruned=q["pruned_"+s+"__outputs"][:,n*8:(n+1)*8]
    print("\n",s,"source/merged/pruning-only predictions")
    print(np.stack([ref.argmax(1),merged.argmax(1),pruned.argmax(1)],axis=1))
    for name,y in [("merged",merged),("pruning-only",pruned)]:
        e=center(y)-center(ref)
        print(name,"centered logit RMSE",np.sqrt(np.mean(e**2)),
              "per-image max error",np.max(np.abs(e),axis=1),
              "agreement",np.mean(y.argmax(1)==ref.argmax(1)))
    e=center(merged)-center(pruned)
    print("folding-only centered errors",e)
    keep=m[s+"_conv6_keep"]
    print("packed feature copy max discrepancy",
          np.max(np.abs(q["answer__pooled"][:,n*64:(n+1)*64]-p[s+"__pooled"][:,keep])))
    print("collapsed source fc1 zeros per image",
          np.sum(p[s+"__fc1"][:,m[s+"_fc1_affine"]]==0,axis=1))
    print("omitted source fc1 max per image",
          p[s+"__fc1"][:,m[s+"_fc1_off"]].max(axis=1))
