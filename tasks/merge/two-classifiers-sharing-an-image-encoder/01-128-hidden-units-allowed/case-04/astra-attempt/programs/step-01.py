# WHY: Inspect weight shapes and sign-certified linear or inactive fc1 units, without running any network.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for head in ("A", "B"):
    U = W[f"{head}_fc1_w"]
    b = W[f"{head}_fc1_b"]
    V = W[f"{head}_fc2_w"]
    positive = np.all(U >= 0, axis=1) & (b >= 0)
    inactive = np.all(U <= 0, axis=1) & (b <= 0)
    print(head, "shapes", U.shape, b.shape, V.shape,
          "nonnegative", int(positive.sum()), "nonpositive", int(inactive.sum()),
          "remaining", int((~(positive | inactive)).sum()))
    print("positive indices:", np.flatnonzero(positive))
    print("remaining weight/bias ranges:",
          U[~positive].min(), U[~positive].max(),
          b[~positive].min(), b[~positive].max())
