# WHY: Summarize all recorded EXECUTE results by predeclared probe family, without fitting or running a network.
import numpy as np
from scipy.special import softmax
def load(ids): return np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in ids])
p=load(list(range(3,16))+list(range(26,37)))
b=load(list(range(16,26)))
t=load([1,2]+list(range(37,51)))
np.savez("/work/all_results.npz",portrait=p,body=b,texture=t)
print("Shapes:",p.shape,b.shape,t.shape)
for name,a in [("portrait",p),("body",b),("texture",t)]:
    flat=a.reshape(-1,16)
    pr=softmax(a,axis=-1)
    pred=a.argmax(-1)
    idx=np.arange(16)
    other=a.copy();other[:,idx,idx]=-np.inf
    marg=a[:,idx,idx]-other.max(-1)
    print("\n",name)
    print("all wins:",np.bincount(pred.ravel(),minlength=16))
    if name!="texture":
        print("own wins:",np.sum(pred==idx[None,:],axis=0))
        print("own mean probability:",np.round(pr[:,idx,idx].mean(0),3))
        print("own median margin:",np.round(np.median(marg,axis=0),3))
        print("own max margin:",np.round(np.max(marg,axis=0),3))
        print("most common assigned class per intended breed:",
              [int(np.bincount(pred[:,j],minlength=16).argmax()) for j in range(16)])
    print("max class margin:",np.round([
        np.max(flat[:,j]-np.max(np.delete(flat,j,axis=1),axis=1)) for j in range(16)],3))
a=np.concatenate([p,b],axis=0)
pr=softmax(a,axis=-1)
print("\nMean drawing probability matrix (intended breed rows, output columns):")
for j in range(16):print(j,np.round(pr[:,j].mean(0),3))
allout=np.concatenate([p.reshape(-1,16),b.reshape(-1,16),t.reshape(-1,16)])
print("\nAll 800 winner counts",np.bincount(allout.argmax(-1),minlength=16))
