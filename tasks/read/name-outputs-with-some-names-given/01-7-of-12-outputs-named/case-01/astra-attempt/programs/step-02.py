# WHY: Compare alternative weight contractions and sign-separated head signatures; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A = np.asarray(W["fc2_w"])
Ac = A-A.mean(axis=0)
B = np.asarray(W["fc1_w"])
def cos(X):
    return (X @ X.T) / np.maximum(np.linalg.norm(X,axis=1)[:,None]*np.linalg.norm(X,axis=1)[None,:],1e-20)
signatures = {
    "head positive": np.maximum(A,0),
    "head negative": np.minimum(A,0),
    "centered head positive": np.maximum(Ac,0),
    "centered head negative": np.minimum(Ac,0),
    "head times positive fc1": Ac @ np.maximum(B,0),
    "head times squared fc1": Ac @ B**2,
    "positive head times positive fc1": np.maximum(Ac,0) @ np.maximum(B,0),
}
C6 = np.asarray(W["conv6_w"]).sum(axis=(2,3))
C5 = np.asarray(W["conv5_w"]).sum(axis=(2,3))
signatures["head fc1 conv6 signed"] = Ac @ B @ C6
signatures["head fc1 conv6 conv5 signed"] = Ac @ B @ C6 @ C5
signatures["head fc1 positive conv6"] = Ac @ B @ np.maximum(np.asarray(W["conv6_w"]),0).sum(axis=(2,3))
for name,X in signatures.items():
    print("\n"+name)
    print(cos(X)[[1,2,3,5,10],:])
print("\nfc1 singular values:")
U,s,V = np.linalg.svd(B,full_matrices=False)
print(s[:30])
for power in [-1,-0.5,0,0.5,1,2]:
    X = (Ac@U) * np.maximum(s,0.2)**power
    print("\nsingular-weight power",power)
    print(cos(X)[[1,2,3,5,10],:])
