# WHY: Summarize existing EXECUTE results without fitting or optimizing against them.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=180)
arr=[]
for i in range(1,9):
    z=np.load(f"/work/pass_{i}.npz")
    if i==1: print("saved keys",z.files)
    arr.append(z["source__outputs"])
L=np.stack(arr)
ranks=np.argsort(np.argsort(-L,axis=-1),axis=-1)+1
p=softmax(L,axis=-1)
print("Overall output wins",np.bincount(L.argmax(-1).ravel(),minlength=16))
print("Overall mean logits",L.mean(axis=(0,1)))
print("Overall maximum logits",L.max(axis=(0,1)))
print("Mean logits by rendering description (row) and output (column)")
print(L.mean(axis=0))
print("Per-description own-unit statistics: id wins mean-rank mean-logit mean-prob mean-margin")
for j in range(16):
    others=np.delete(L[:,j,:],j,axis=1)
    print(j, np.sum(L[:,j,:].argmax(-1)==j),
          round(ranks[:,j,j].mean(),2),round(L[:,j,j].mean(),3),
          round(p[:,j,j].mean(),3),
          round((L[:,j,j]-others.max(axis=-1)).mean(),3))
np.save("/work/logits_first128.npy",L)
