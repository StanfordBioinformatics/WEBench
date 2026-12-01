# WHY: Summarize all fixed-probe results, preserve the weights, and write the diagnostic mask.
import numpy as np
from scipy.special import softmax

order=[18,19,20,2,3,4,5,6,7,10,11,21,0,22,23,24,25,8,9,1,12,13,14,15,16,17]+list(range(26,50))
assert sorted(order)==list(range(50))
logits=np.empty((800,16),dtype=np.float64)
for p,b in enumerate(order,1):
    a=np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(16,16)
    logits[b*16:(b+1)*16]=a
prob=softmax(logits,axis=1)
wins=np.bincount(logits.argmax(1),minlength=16)
margins=np.column_stack([logits[:,j]-np.delete(logits,j,axis=1).max(1) for j in range(16)])
print("unit | wins | maximum probability | maximum margin")
for j in range(16):
    print(j,int(wins[j]),round(float(prob[:,j].max()),4),round(float(margins[:,j].max()),4))
for name,lo,hi in [("colour",0,32),("texture",32,288),("portrait",288,800)]:
    print(name,"wins:",np.bincount(logits[lo:hi].argmax(1),minlength=16))
print("Units with no wins:",np.flatnonzero(wins==0))

mask=np.zeros(16,dtype=np.float64)
mask[[9,14,15]]=1.0
np.savez("/work/answer.npz",mask=mask)
np.savez("/work/final_diagnostic_summary.npz",logits=logits,wins=wins,
         max_probability=prob.max(0),max_margin=margins.max(0))
original=np.load("/work/weights.npz")
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
assert mask.shape==(16,) and mask.dtype==np.float64 and mask.sum()==3
print("Weights unchanged. Saved mask:",mask)
