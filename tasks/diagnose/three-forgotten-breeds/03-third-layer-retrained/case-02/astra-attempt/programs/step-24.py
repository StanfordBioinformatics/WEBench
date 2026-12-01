# WHY: Summarize saved EXECUTE logits without running or fitting a network.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=200)
out=[]
for p in range(1,17):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1:print("result keys",z.files)
    key=[k for k in z.files if "output" in k][0]
    out.append(np.asarray(z[key]).reshape(-1,16))
L=np.concatenate(out)
np.save("/work/probe_logits.npy",L)
for name,ii in [
    ("textures",np.arange(64)),("all_heads",np.arange(64,256)),
    ("cat_heads",np.arange(64,256,2)),("dog_heads",np.arange(65,256,2))]:
    a=L[ii]; p=softmax(a,axis=1)
    margins=np.empty_like(a)
    for j in range(16):
        margins[:,j]=a[:,j]-np.max(np.delete(a,j,axis=1),axis=1)
    print("\n",name)
    print("wins",np.bincount(a.argmax(1),minlength=16))
    print("mean probability",p.mean(0))
    print("max probability",p.max(0))
    print("max margin",margins.max(0))
    print("mean centered logits",(a-a.mean(1,keepdims=True)).mean(0))
# Grouped coat-pattern results, independent of breed labels.
for pat in range(4):
    ii=np.array([64+j for j in range(192) if (j//16)%4==pat])
    a=L[ii]
    print("pattern",pat,"wins",np.bincount(a.argmax(1),minlength=16),"max logits",a.max(0))
