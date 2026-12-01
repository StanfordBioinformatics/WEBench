# WHY: Measure distances and contrasts between weight-derived unit vectors
# and named anchors. This uses no behavioral examples or EXECUTE results.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"]); F=F-F.mean(0)
representations=[("fc2",F)]
Z=F@np.asarray(W["fc1_w"])
representations.append(("head product",Z))
for i in [6,5]:
    Z=Z@np.asarray(W[f"conv{i}_w"]).sum((2,3))
    representations.append((f"through conv{i}",Z))
for name,Z in representations:
    Z=Z/(np.linalg.norm(Z,axis=1,keepdims=True)+1e-15)
    C=Z@Z.T
    # Contrast labels describe the known breeds, not asserted network features.
    pale=0.5*(Z[4]+Z[10])-Z[9]
    furry=(Z[4]+Z[9]+Z[10])/3-Z[1]
    pale_orth=pale-furry*np.dot(pale,furry)/np.dot(furry,furry)
    dark=Z[9]-Z[10]
    pointer=Z[1]-Z[0]
    D=np.stack([pale,pale_orth,furry,dark,pointer])
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    print("\n",name)
    print("Columns: pale-anchor contrast; same orthogonal to fur contrast;"
          " fur-anchor contrast; Scottie-Wheaten; Pointer-Cocker")
    print(np.c_[np.arange(12),Z@D.T])
    print("Remaining quartet cosine [5,7,8,11]:")
    print(C[np.ix_([5,7,8,11],[5,7,8,11])])
    print("Rank of unknown units by similarity to Pointer:",
          [int(u) for u in sorted([2,3,5,6,7,8,11],key=lambda u:-C[u,1])])
