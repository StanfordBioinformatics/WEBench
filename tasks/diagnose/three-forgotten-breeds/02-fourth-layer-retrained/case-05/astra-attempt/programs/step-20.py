# WHY: Summarize saved EXECUTE outputs without running or fitting a network.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for p in [1,2]:
    f=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",f.files)
def read(p):
    f=np.load(f"/work/pass_{p}.npz")
    return f["source__outputs"]
for name,ps in [("fields",[1]),("faces",range(2,10))]:
    z=np.concatenate([read(p) for p in ps])
    prob=softmax(z,axis=1)
    centered=z-z.mean(1,keepdims=True)
    count=np.bincount(z.argmax(1),minlength=16)
    second=np.bincount(np.argsort(z,axis=1)[:,-2],minlength=16)
    print("\n",name,"N",len(z))
    print("class, top1 count, top2 count, mean prob, max prob, centered mean, centered 90th percentile")
    for j in range(16):
        print(j,count[j],count[j]+second[j],round(prob[:,j].mean(),4),
              round(prob[:,j].max(),4),round(centered[:,j].mean(),3),
              round(np.percentile(centered[:,j],90),3))
