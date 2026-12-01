# WHY: Project weight changes onto the classifier's centered row space; this is weight-only linear algebra, not regression on network behavior.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
D=np.concatenate([(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1) for s in ["A","B"]])
_,_,vt=np.linalg.svd(D,full_matrices=False)
v=vt[0]
if v.sum()>0:v=-v
for s in ["A","B"]:
    f=W[s+"_fc1_w"]
    fd=f-W["base_fc1_w"]
    h=W[s+"_fc2_w"]; h=h-h.mean(0)
    _,_,vh=np.linalg.svd(h,full_matrices=False)
    P=vh[:7].T@vh[:7]
    cls=P@fd
    cscore=np.linalg.norm(cls,axis=0)
    q=W[s+"_conv6_w"].reshape(128,-1)@v
    print("\n",s,"c6 class-associated column norms sorted",np.sort(cscore))
    print("c6 q>.5 count",sum(q>.5),"score quant",np.quantile(cscore[q>.5],[0,.25,.5,.75,1]))
    print("c6 q<=.5 score quant",np.quantile(cscore[q<=.5],[0,.25,.5,.75,1]))
    print("c6 highest64 class score indices",np.sort(np.argsort(cscore)[-64:]))
    print("c6 [index, q, classscore, remaining colchange]")
    rest=np.linalg.norm(fd-cls,axis=0)
    for i in range(128):
        print(i,*np.round([q[i],cscore[i],rest[i]],4))
    us,ss,vfs=np.linalg.svd(fd,full_matrices=False)
    print("fc1 delta: head-space fraction per top-left singular direction",
          np.linalg.norm(vh[:7]@us[:,:16],axis=0))
    # Per-neuron association between its classifier weights and incoming change.
    agreement=np.sum(fd*cls,axis=1)
    print("fc1 class-associated energy sorted",np.sort(agreement))
