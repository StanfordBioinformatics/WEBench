# WHY: Summarize recorded EXECUTE logits without fitting or evaluating a network.
import numpy as np
from scipy.special import softmax
def load(p):
    f=np.load(f"/work/pass_{p}.npz")
    print("keys",p,f.files) if p==1 else None
    return f[f.files[0]]
T=load(1); S=load(2); P=np.stack([load(i) for i in range(3,11)])
for name,Z in [("texture",T),("simple shapes",S),("portraits",P.reshape(-1,16))]:
    C=Z-Z.mean(1,keepdims=True)
    prob=softmax(Z,axis=1)
    print(name)
    print("wins",np.bincount(Z.argmax(1),minlength=16))
    print("centered mean",np.round(C.mean(0),2))
    print("centered 90%",np.round(np.quantile(C,.9,axis=0),2))
    print("max probability",np.round(prob.max(0),3))
    print("max margin",np.round((Z-np.max(np.where(np.eye(16)[None,:,:],-np.inf,Z[:,None,:]),axis=2)).max(0),2))
print("Portrait intended-breed mean probability",np.round(np.diag(softmax(P,axis=2).mean(0)),3))
print("Portrait intended-breed mean centered logit",np.round(np.diag((P-P.mean(2,keepdims=True)).mean(0)),2))
print("Mean portrait logits, row=intended drawing; column=output")
print(np.round(P.mean(0),1))
np.savez("/work/probe_summary_first.npz",textures=T,shapes=S,portraits=P)
