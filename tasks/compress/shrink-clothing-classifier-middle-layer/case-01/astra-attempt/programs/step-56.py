# WHY: Aggregate saved EXECUTE results and compare fixed candidates; no network runs or weight fitting.
import numpy as np, json
from scipy.special import softmax, logsumexp
def read(p):
    f=np.load(f"/work/pass_{p}.npz")
    return f[f.files[0]]
src=np.concatenate([read(1)]+[read(p) for p in [26,31,36,41,46]])
pred=src.argmax(1)
probs=softmax(src,axis=1)
sc=src-src.mean(1,keepdims=True)
records=[]
for idx,offset in [(0,1),(2,2),(3,3),(9,4)]:
    arr=np.concatenate([read(idx+2)]+[read(p+offset) for p in [26,31,36,41,46]])
    cp=arr.argmax(1)
    n=len(pred);k=int(np.sum(cp==pred));q=k/n;z=1.959963984540054
    den=1+z*z/n
    mid=(q+z*z/(2*n))/den
    rad=z*np.sqrt(q*(1-q)/n+z*z/(4*n*n))/den
    kl=np.mean(np.sum(probs*(np.log(np.maximum(probs,1e-30))-(arr-logsumexp(arr,axis=1,keepdims=True))),axis=1))
    mse=np.mean((arr-arr.mean(1,keepdims=True)-sc)**2)
    margin=src[np.arange(n),pred]-src[np.arange(n),cp]
    r=dict(index=idx,agreement=k,n=n,rate=q,wilson=[mid-rad,mid+rad],
           kl=float(kl),centered_mse=float(mse),mean_source_margin_lost=float(margin.mean()),
           mismatches=np.flatnonzero(cp!=pred).tolist())
    records.append(r)
    print(r)
    print("class agreement", {c:(int(np.sum((pred==c)&(cp==c))),int(np.sum(pred==c))) for c in range(10)})
    np.savez(f"/work/comparison_{idx:02d}.npz",source=src,candidate=arr)
json.dump(records,open("/work/final_comparison.json","w"),indent=2)
