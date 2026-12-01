# WHY: Descriptively summarize existing EXECUTE outputs and enumerate combinatorial constraints, without fitting.
import numpy as np, itertools
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
logs=[]
for p in range(1,7):
    z=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",z.files) if p==1 else None
    key=next(k for k in z.files if "outputs" in k)
    logs.append(z[key])
L=np.concatenate(logs).reshape(-1,8,8)
print("Portrait mean probabilities, 12 fixed variants per breed:\n",softmax(L,axis=-1).mean(0))
print("Portrait mean logits:\n",L.mean(0))
print("Wins:\n",np.stack([np.bincount(L[:,j].argmax(1),minlength=8) for j in range(8)]))
print("Compatible all-HIGH hypotheses with the tentative texture pair associations:")
for a,b,c,d in itertools.product(range(2),repeat=4):
    f=np.zeros(8,dtype=int)
    f[[0,3]]=[2,5] if a==0 else [5,2]
    f[[4,7]]=[1,6] if b==0 else [6,1]
    f[[1,2]]=[0,4] if c==0 else [4,0]
    f[[5,6]]=[3,7] if d==0 else [7,3]
    unseen=set(range(8)); cyc=[]
    while unseen:
        u=min(unseen); cc=[]
        while u not in cc:
            cc.append(u); unseen.discard(u);u=int(f[u])
        cyc.append(cc)
    if all(len(cc) in [2,4] for cc in cyc):
        print(f.tolist(),cyc)
