# WHY: Compare weight-space update directions, row-mean changes, biases, and row identities.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
D1 = [W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)]
D2 = [W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)]
def center(X):
    return X - X.mean(axis=1, keepdims=True)
def fit(X, Y):
    den = np.sum(X*X)
    a = np.sum(X*Y)/den if den else 0.
    return a, np.linalg.norm(Y-a*X)
m1 = A[:,:128].mean(axis=1)
m2 = B[:,:128].mean(axis=1)
print("source fc1 row-constant norm", np.linalg.norm(m1)*np.sqrt(128))
print("source fc2 bias", B[:,-1])
for j in range(10):
    C1, C2 = A+D1[j], B+D2[j]
    s, r = fit(-m1, D1[j][:,:128].mean(axis=1))
    print("\nCAND", j, "fc1 mean step vs -source mean: scale/resid", (s,r))
    print("fc1 final mean min/max/norm", C1[:,:128].mean(1).min(), C1[:,:128].mean(1).max(), np.linalg.norm(C1[:,:128].mean(1)))
    print("fc2 final means", C2[:,:128].mean(1))
    print("fc2 bias step", D2[j][:,-1])
    print("fc2 final biases", C2[:,-1])
    for name, C, S in [("fc1", C1, A), ("fc2", C2, B)]:
        X, Y = center(C[:,:128]), center(S[:,:128])
        X = X / np.linalg.norm(X,axis=1,keepdims=True)
        Y = Y / np.linalg.norm(Y,axis=1,keepdims=True)
        cos = X @ Y.T
        nearest = np.argmax(cos, axis=1)
        bad = np.flatnonzero(nearest != np.arange(len(nearest)))
        print(name, "centered self cosine min/mean", np.diag(cos).min(), np.diag(cos).mean(),
              "non-self best row matches", [(int(k),int(nearest[k])) for k in bad])
print("\nNear scaled pairs (relative residual < .3):")
for name, DD in [("D1",D1),("D2",D2),
                 ("D1means",[d[:,:128].mean(1) for d in D1]),
                 ("D2weights",[d[:,:128] for d in D2])]:
    print(name)
    for j in range(10):
        for k in range(j+1,10):
            a,r = fit(DD[j], DD[k])
            rel = r/max(np.linalg.norm(DD[k]),1e-20)
            if rel < .3:
                print(j,k,"scale",a,"relative residual",rel)
