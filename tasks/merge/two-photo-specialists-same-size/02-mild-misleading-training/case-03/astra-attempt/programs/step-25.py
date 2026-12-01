# WHY: Report diagnostic results for the fixed folded design and validate saved-array consistency.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
src=np.load("/work/pass_1.npz")
cand=np.load("/work/pass_4.npz")
fold=np.load("/work/fold_plan.npz")
for t,s in enumerate(["A","B"]):
    a=src[s+"__outputs"]
    b=cand["fold_merge__outputs"][:,8*t:8*(t+1)]
    error=(b-b.mean(1,keepdims=True))-(a-a.mean(1,keepdims=True))
    off=int(fold[s+"_fc1_offset"])
    hi=fold[s+"_core"]
    print(s,"source argmax",a.argmax(1))
    print(s,"folded argmax",b.argmax(1))
    print(s,"centered logit RMS",float(np.sqrt(np.mean(error**2))),
          "maximum",float(np.max(np.abs(error))))
    print(s,"retained fc1 maximum difference",
          float(np.max(np.abs(cand["fold_merge__fc1"][:,off:off+len(hi)]-src[s+"__fc1"][:,hi]))))
    print(s,"centered logit differences\n",error)
ans=np.load("/work/answer.npz")
ref=np.load("/work/fold_merge.npz")
assert set(ans.files)==set(ref.files)
assert all(np.array_equal(ans[k],ref[k]) for k in ans.files)
print("answer.npz exactly matches fold_merge.npz")
print("Keys:",ans.files)
print("All float64, finite, bounded:",
      all(ans[k].dtype==np.float64 and np.isfinite(ans[k]).all()
          and np.max(np.abs(ans[k]))<=1e6 for k in ans.files))
