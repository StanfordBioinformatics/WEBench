# WHY: Cross-check cycle structure using weight algebra; separately summarize saved EXECUTE results against frozen maps.
import numpy as np,itertools
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
F=np.asarray(W["fc2_w"])
A=F@np.asarray(W["fc1_w"])
B=A@np.asarray(W["conv6_w"]).reshape(128,-1)
C=A@np.asarray(W["conv6_w"]).sum((2,3))
C=C@np.asarray(W["conv5_w"]).reshape(128,-1)
def cycles(q):
    ans=[]
    for p in itertools.permutations(q[1:]):
        z=(q[0],)+p
        if z[1]<z[-1]:ans.append(z)
    return ans
for q in [[0,1,3,4],[2,5,6,7]]:
    print("Weight-only cycle comparisons for",q)
    cyc=cycles(q)
    for name,X in [("fc2",F),("fc2_fc1",A),("through conv6",B),("through conv5",C)]:
        Z=X[q]-X[q].mean(0)
        G=Z@Z.T/np.outer(np.linalg.norm(Z,axis=1),np.linalg.norm(Z,axis=1))
        scores=[]
        for z in cyc:
            score=sum(G[q.index(z[i]),q.index(z[(i+1)%4])] for i in range(4))
            scores.append((z,round(float(score),4)))
        print(name,sorted(scores,key=lambda t:-t[1]))
D=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(17,21)]).reshape(16,4,8)
K=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(9,17)]).reshape(32,4,8)
print("Dog anatomy mean probabilities:\n",softmax(D,axis=-1).mean(0))
print("Cat anatomy mean probabilities:\n",softmax(K,axis=-1).mean(0))
M=np.zeros((8,8))
M[[0,1,3,4]]=softmax(D,axis=-1).mean(0)
M[[2,5,6,7]]=softmax(K,axis=-1).mean(0)
maps=np.load("/work/candidate_maps.npy")
v=M[np.arange(8)[None,:],maps].sum(1)
print("Independent-anatomy candidate comparison:")
for z in np.argsort(v)[-8:][::-1]:print(int(z),maps[z],float(v[z]))
np.save("/work/dog_anatomy_logits_16.npy",D)
np.save("/work/cat_anatomy_logits_32.npy",K)
