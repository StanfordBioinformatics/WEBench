# WHY: Prepare domain-boundary test inputs using LP witnesses, and summarize EXECUTE results.
import numpy as np
from scipy.optimize import linprog
s=np.load("/work/source_arrays.npz")
r=np.load("/work/reduction.npz")
p=np.load("/work/pass_1.npz")
print("Saved result keys:",p.files)
src=p["source__outputs"]; tgt=p["answer__outputs"]
print("Pass 1 maximum absolute error:",np.max(abs(tgt-src)))
print("Pass 1 maximum normalized error:",np.max(abs(tgt-src)/np.maximum(1,abs(src))))

lo,hi=s["box_lo"],s["box_hi"]
# Maximize distance to the box faces subject to one source hinge-plane equality.
Aub=np.vstack([np.c_[np.eye(3),np.ones(3)],
               np.c_[-np.eye(3),np.ones(3)]])
bub=np.r_[hi,-lo]
witnesses=[]
for i in r["reps"].astype(int):
    eq=np.r_[s["src_W1"][i],0.][None,:]
    res=linprog([0.,0.,0.,-1.],A_ub=Aub,b_ub=bub,
                A_eq=eq,b_eq=[-s["src_b1"][i]],
                bounds=[(None,None)]*3+[(0,None)],method="highs")
    assert res.success
    witnesses.append(res.x[:3])
    print("Hinge",i,"LP interior margin:",res.x[3])
np.save("/work/hinge_inputs.npy",np.array(witnesses))
rng=np.random.default_rng(202601)
np.save("/work/random_inputs.npy",lo+(hi-lo)*rng.random((8,3)))
print("Saved eight hinge-plane witnesses and eight random inputs.")
