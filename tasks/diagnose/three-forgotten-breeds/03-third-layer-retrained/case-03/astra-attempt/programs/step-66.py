# WHY: Summarize all recorded EXECUTE results; no network evaluation or behavior fitting.
import numpy as np
from scipy.special import softmax
def out(p): return np.load(f"/work/pass_{p}.npz")["source__outputs"]
families={
 "textures": [1,18,19,36,37,38,39,40],
 "simple_shapes": [2]+list(range(11,18)),
 "portraits": list(range(3,11))+list(range(41,51)),
 "scenes": list(range(20,36)),
}
allout=[]
for name,passes in families.items():
    Z=np.concatenate([out(p) for p in passes])
    allout.append(Z)
    Q=softmax(Z,axis=1)
    margins=np.empty_like(Z)
    for j in range(16): margins[:,j]=Z[:,j]-np.max(np.delete(Z,j,axis=1),axis=1)
    print(name,"n",len(Z),"passes",passes)
    print("wins",np.bincount(Z.argmax(1),minlength=16))
    print("max probability",np.round(Q.max(0),3))
    print("best margin",np.round(margins.max(0),2))
    print("top-5% mean probability",np.round(np.sort(Q,axis=0)[-max(1,len(Z)//20):].mean(0),3))
    if name in ["portraits","scenes"]:
        pred=Z.argmax(1).reshape(-1,16)
        P=Q.reshape(-1,16,16)
        print("own drawing wins",np.sum(pred==np.arange(16),axis=0))
        print("own drawing mean probability",np.round(np.diag(P.mean(0)),3))
Z=np.concatenate(allout)
print("ALL n",len(Z),"wins",np.bincount(Z.argmax(1),minlength=16))
np.savez("/work/all_probe_results.npz",**{k:np.concatenate([out(p) for p in v]) for k,v in families.items()})
# Report the original weight-only ensemble, without tuning it to the probes.
e=np.load("/work/moment_ensemble.npz")
print("Weight-only mean ranks:",np.round(e["ranks"].mean(0),2))
