# WHY: Summarize saved EXECUTE results directly; no network evaluation, regression, or parameter fitting is performed.
import numpy as np
from scipy.special import softmax
names=["Birman","Chihuahua","Japanese Chin","Persian","Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]
parts=[]
for p in range(1,49):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved result keys:",z.files)
    parts.append(np.asarray(z["source__outputs"]).reshape(16,8))
L=np.concatenate(parts).reshape(96,8,8)
P=softmax(L,axis=2)
np.savez("/work/probe_summary.npz",logits=L,probabilities=P)
for lo,hi in [(0,32),(32,64),(64,96),(0,96)]:
    print("\nVariants",lo,"through",hi-1,"mean softmax:")
    for j,name in enumerate(names):
        print(name,np.round(P[lo:hi,j].mean(axis=0),3))
print("\nMean logits:")
print(np.round(L.mean(axis=0),3))
print("\nBirman-minus-Siamese paired logit contrasts:")
for a,b in [(3,5),(3,6),(5,6)]:
    v=(L[:,0,a]-L[:,0,b])-(L[:,6,a]-L[:,6,b])
    print((a,b),"group means",[round(float(v[k:k+32].mean()),3) for k in [0,32,64]],
          "overall",round(float(v.mean()),3))
print("\nControls mean softmax:")
for p in [49,50]:
    C=np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(16,8)
    print(p,np.round(softmax(C,axis=1).mean(axis=0),3))
orig=np.load("/work/weight_copy.npz")
assert all(np.array_equal(np.asarray(W[k]),orig[k]) for k in W)
print("Every supplied weight array remains identical to the initial copy.")
