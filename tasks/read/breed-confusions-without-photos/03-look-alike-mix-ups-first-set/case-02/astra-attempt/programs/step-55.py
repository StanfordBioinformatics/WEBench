# WHY: Aggregate the completed EXECUTE measurements and inspect fixed class contrasts without fitting or changing candidate answers.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4,suppress=True,linewidth=155)
order=[0,1,2,3,32,33,34,16,17,18,19]+list(range(4,16))+list(range(20,32))+list(range(35,48))
assert len(order)==48 and sorted(order)==list(range(48))
L=np.empty((96,8,8))
for p,b in enumerate(order,1):
    a=np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8)
    L[2*b:2*b+2]=a
P=softmax(L,axis=2)
np.savez("/work/all_observations.npz",logits=L,probabilities=P,pass_bank_order=np.array(order))
print("Mean softmax, rows in listed breed order:\n",P.mean(axis=0))
print("Mean logits:\n",L.mean(axis=0))
print("Argmax frequencies:\n",np.stack([(L.argmax(axis=2)==u).mean(axis=0) for u in range(8)],axis=1))
for family in range(3):
    A=L[family*32:(family+1)*32]
    print("\nFamily",family,"mean softmax:\n",softmax(A,axis=2).mean(axis=0))
# Contrasts chosen from the prebuilt candidate orientations, not optimized from observations.
for ja,jb,ua,ub in [(0,3,0,3),(5,6,5,6),(1,7,2,1),(2,4,4,7)]:
    D=(L[:,ja,ua]-L[:,ja,ub])-(L[:,jb,ua]-L[:,jb,ub])
    print("\nBreed pair",(ja,jb),"unit orientation",(ua,ub),
          "mean paired logit contrast",D.mean(),
          "SE across fixed variants",D.std(ddof=1)/np.sqrt(len(D)),
          "positive fraction",np.mean(D>0),
          "family means",[D[k*32:(k+1)*32].mean() for k in range(3)])
    print("Background-group means",[D[k::4].mean() for k in range(4)])
print("\nFixed candidates still unchanged:\n",np.load("/work/fixed_candidates.npz")["maps"])
