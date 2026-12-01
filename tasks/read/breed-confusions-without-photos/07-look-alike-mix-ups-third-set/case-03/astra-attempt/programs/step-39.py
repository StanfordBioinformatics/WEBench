# WHY: Summarize all saved probe outputs and report fixed class contrasts without fitting a model or searching answers.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4,suppress=True,linewidth=150)
L=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,33)]).reshape(64,8,8)
P=softmax(L,axis=2)
print("All-illustration mean probabilities:\n",P.mean(axis=0))
print("All-illustration mean logits:\n",L.mean(axis=0))
for ix in [[0,1,3,4],[2,5,6,7]]:
    A=L[:,ix][:,:,ix]
    M=A.mean(axis=0)
    print("Quad",ix)
    print("Double-centered descriptive means:\n",M-M.mean(axis=0)-M.mean(axis=1,keepdims=True)+M.mean())
    print("Mean within-quad probabilities:\n",softmax(A,axis=2).mean(axis=0))
for a,b in [(3,0),(1,4),(6,2),(5,7)]:
    D=L[:,:,a]-L[:,:,b]
    print("Contrast",a,b,"means",D.mean(axis=0))
    print("  Background strata:")
    for t in range(4):
        print(t,D[np.arange(64)%4==t].mean(axis=0))
# Report differences of paired contrasts as descriptive measurements only.
contrasts=[
    ("Basset vs Beagle, unit 3-minus-0",0,1,3,0),
    ("Setter vs Cocker, unit 1-minus-4",4,3,1,4),
    ("Birman vs Ragdoll, unit 6-minus-2",2,6,6,2),
    ("Persian vs Siamese, unit 5-minus-7",5,7,5,7)]
for name,j,k,a,b in contrasts:
    d=(L[:,j,a]-L[:,j,b])-(L[:,k,a]-L[:,k,b])
    print(name,"mean",d.mean(),"std",d.std(),"positive count",int((d>0).sum()),"/64")
np.savez("/work/probe_summary_all.npz",logits=L,probabilities=P)
