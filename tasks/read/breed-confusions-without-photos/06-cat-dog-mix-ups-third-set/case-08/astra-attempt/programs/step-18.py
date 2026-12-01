# WHY: Summarize already-returned EXECUTE measurements, and independently compare fixed pairings by weight-only similarities; no fitting or network evaluation.
import numpy as np, itertools
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=180)
batches=[0,1,2,3,16,17,18,19,32,33,34,35]
outs=[]
for p,b in enumerate(batches,1):
    z=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",z.files) if p==1 else None
    key=next(k for k in z.files if "outputs" in k)
    a=z[key]
    if a.ndim==3: a=a.reshape(-1,8)
    outs.append(a)
outs=np.stack(outs)
np.save("/work/measured_logits.npy",outs)
np.save("/work/measured_batches.npy",np.array(batches))
for k,name in enumerate(["portrait","side view","coat"]):
    a=outs[4*k:4*k+4].reshape(4,8,2,8).transpose(1,0,2,3).reshape(8,8,8)
    print(name,"mean softmax\n",softmax(a,axis=-1).mean(1))
    print(name,"mean logits\n",a.mean(1))
    print(name,"argmax counts\n",np.array([np.bincount(v.argmax(-1),minlength=8) for v in a]))
cat=[0,3,4,7]; dog=[1,2,5,6]
F=W["fc2_w"]-W["fc2_w"].mean(0)
D=F
for name,M in [("head",np.eye(128)),("head_fc1",W["fc1_w"]),
               ("head_fc1_conv6",W["conv6_w"].sum((2,3)))]:
    D=D@M
    G=D@D.T
    C=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
    scores=[]
    for perm in itertools.permutations(dog):
        pairs=list(zip(cat,perm))
        scores.append((sum(C[i,j] for i,j in pairs),pairs))
    print(name,"top weight-only pairings")
    for score,pairs in sorted(scores,reverse=True)[:6]:
        print(round(score,4),pairs)
    a=D[0]-D[3]; b=D[1]-D[2]
    print("contrast (0-3) alignment (1-2)",float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))))
