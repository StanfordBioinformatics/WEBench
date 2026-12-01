# WHY: Analyze EXECUTE measurements and weight-only geometry; prepare deterministic image augmentations.
import numpy as np
P = [np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
G = np.concatenate([p["source__features"] for p in P])
H = np.concatenate([p["source__hidden"] for p in P])
L = np.concatenate([p["source__outputs"] for p in P])
np.savez("/work/baseline.npz", G=G, H=H, L=L)
breeds = np.r_[np.full(4,3), W["close_breeds"], W["unrelated_breeds"]].astype(int)
np.save("/work/breeds.npy", breeds)
print("Measured logits (first 12):\n", np.round(L[:12],2))
print("Baseline predictions:", L.argmax(1))
print("Feature mean norms by breed:")
for b in range(16):
    g=G[breeds==b]
    print(b, round(np.linalg.norm(g.mean(0)),3),
          "rms variation", round(np.sqrt(np.mean(np.sum((g-g.mean(0))**2,axis=1))),3))
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); C=np.asarray(W["fc2_w"])
importance=np.linalg.norm(np.maximum(A,0),axis=1)*np.linalg.norm(C-C.mean(0),axis=0)
print("Lowest weight-only positive-part importance:")
for j in np.argsort(importance)[:32]:
    print(int(j), "importance", round(importance[j],4),
          "positive-norm", round(np.linalg.norm(np.maximum(A[j],0)),4),
          "b", round(b[j],4), "fc2", np.round(C[:,j],4))
print("Always-zero hidden units in measured examples:", np.flatnonzero(H.max(0)==0))
X=np.load("/work/examples.npy")
aug=[]; ids=[]
# Horizontal mirrors of all examples.
for i,x in enumerate(X):
    aug.append(x[:,:,::-1].copy()); ids.append(i)
# Four training-sized shifts, both orientations, for target and close examples.
for dy,dx in ((-4,0),(4,0),(0,-4),(0,4)):
    for flip in (False,True):
        for i,x in enumerate(X[:12]):
            y=x[:,:,::-1] if flip else x
            pad=np.pad(y,((0,0),(4,4),(4,4)),mode="edge")
            aug.append(pad[:,4+dy:68+dy,4+dx:68+dx].copy()); ids.append(i)
np.save("/work/aug_ids.npy",np.array(ids))
for start in range(0,len(aug),16):
    np.save(f"/work/aug_{start}.npy",np.stack(aug[start:start+16]))
print("Prepared",len(aug),"augmented photographs.")
