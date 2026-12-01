# WHY: Analyze EXECUTE results and compare only previously constructed map candidates; no fitting or network evaluation.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
outs=[]
for p in range(1,9):
    f=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",f.files) if p==1 else None
    key=next(k for k in f.files if "outputs" in k)
    outs.append(f[key])
L=np.concatenate(outs).reshape(16,8,8)
P=softmax(L,axis=-1)
print("Mean probabilities:\n",P.mean(0))
print("Mean logits:\n",L.mean(0))
print("Close-up mean probabilities:\n",P[np.arange(16)%4<2].mean(0))
print("Wider-frame mean probabilities:\n",P[np.arange(16)%4>=2].mean(0))
print("Argmax counts:")
for j in range(8): print(j,np.bincount(P[:,j].argmax(1),minlength=8))
C=np.load("/work/map_candidates.npy")
for measure,A in [("mean probability",P.mean(0)),("mean log probability",np.log(P+1e-30).mean(0))]:
    scores=A[np.arange(8)[None,:],C].sum(1)
    print("\nFixed candidate comparison:",measure)
    for k in np.argsort(scores)[-12:][::-1]:print(C[k].tolist(),round(float(scores[k]),3))
for f in [[2,5,3,4,0,7,1,6],[2,6,3,4,0,7,1,5]]:
    print("Specific hypothesis",f,"probabilities",P.mean(0)[np.arange(8),f],
          "mean logits",L.mean(0)[np.arange(8),f])
np.savez("/work/probe_summary_first.npz",logits=L,probs=P)
