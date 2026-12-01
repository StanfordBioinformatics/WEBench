# WHY: Summarize saved EXECUTE outputs without fitting a model or changing probes.
import numpy as np
from scipy.special import softmax
outs=[]
for i in range(1,11):
    z=np.load(f"/work/pass_{i}.npz")
    print("pass",i,[(k,z[k].shape) for k in z.files]) if i==1 else None
    key=next(k for k in z.files if "outputs" in k)
    outs.append(z[key].reshape(-1,16))
for name,ys in [("all",np.concatenate(outs)),("drawings",np.concatenate(outs[2:]))]:
    p=softmax(ys,axis=1)
    other=np.array([np.max(np.delete(ys,j,axis=1),axis=1) for j in range(16)]).T
    margin=ys-other
    print("\n",name,len(ys))
    print("wins",np.bincount(ys.argmax(1),minlength=16))
    print("mean probabilities",np.round(p.mean(0),4))
    print("max probabilities",np.round(p.max(0),4))
    print("best margins",np.round(margin.max(0),3))
    print("95% margins",np.round(np.quantile(margin,.95,axis=0),3))
    print("mean centered logits",np.round((ys-ys.mean(1,keepdims=True)).mean(0),3))
np.save("/work/first_ten_outputs.npy",np.concatenate(outs))
