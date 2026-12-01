# WHY: Summarize EXECUTE results from the fixed suite; do not run a network or optimize an answer.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
arr=[]
for p in range(1,33):
    f=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Result keys",f.files)
    a=np.asarray(f["source__outputs"])
    arr.append(a.reshape(16,8))
L=np.concatenate(arr).reshape(64,8,8)
P=softmax(L,axis=-1)
np.savez("/work/illustration_summary.npz",logits=L,probabilities=P)
names=["Basset","Beagle","Birman","Cocker","Setter","Persian","Ragdoll","Siamese"]
print("Mean softmax, all illustrations:\n",P.mean(axis=0))
print("Winner counts:")
for j in range(8):
    print(names[j],np.bincount(L[:,j].argmax(axis=1),minlength=8))
for s,title in enumerate(["close head","bust","sitting","side body"]):
    print("\nLayout:",title)
    print("Mean softmax\n",P[s*16:(s+1)*16].mean(axis=0))
print("\nPairwise logit margins (first unit minus second):")
for a,b in [(0,1),(3,4),(2,6),(5,7)]:
    print("Output pair",a,b)
    for j in [a,b]:
        d=L[:,j,a]-L[:,j,b]
        print(names[j],"mean",d.mean(),"median",np.median(d),
              "layout means",d.reshape(4,16).mean(axis=1),
              "positive count",int((d>0).sum()))
print("\nMatched-scene differences in pairwise margins, first breed minus second:")
for a,b in [(0,1),(3,4),(2,6),(5,7)]:
    d=(L[:,a,a]-L[:,a,b])-(L[:,b,a]-L[:,b,b])
    print(a,b,"mean",d.mean(),"layout means",d.reshape(4,16).mean(axis=1),
          "positive/negative",int((d>0).sum()),int((d<0).sum()))
