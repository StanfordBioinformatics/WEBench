# WHY: Construct an algebraically prediction-equivalent head from weights only.
# Each head's logits are centered across its classes, preserving its argmax.
# Generate synthetic inputs solely for a later, permitted EXECUTE check.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)

fw = np.zeros((60,128), dtype=np.float64)
fb = np.zeros(60, dtype=np.float64)
vw = np.zeros((15,60), dtype=np.float64)
vb = np.zeros(15, dtype=np.float64)
cursor = 0
audit = {}

for name, start, k in (("A",0,9), ("B",9,6)):
    u = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    v = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    c = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    linear = (u.min(axis=1) >= 0) & (b >= 0)
    nonlinear = ~linear

    # Orthonormal basis for the zero-sum class-logit subspace.
    Q = np.zeros((k,k-1), dtype=np.float64)
    for j in range(k-1):
        scale = np.sqrt((j+1)*(j+2))
        Q[:j+1,j] = 1.0/scale
        Q[j+1,j] = -(j+1)/scale
    P = np.eye(k) - np.ones((k,k))/k
    vc = P @ v
    rows = slice(start,start+k)

    # Preserve every potentially nonlinear source unit.
    n = int(nonlinear.sum())
    fw[cursor:cursor+n] = u[nonlinear]
    fb[cursor:cursor+n] = b[nonlinear]
    vw[rows,cursor:cursor+n] = vc[:,nonlinear]
    cursor += n

    # Collapse the guaranteed-active units, then represent each signed
    # linear form by relu(z)-relu(-z).
    L = vc[:,linear] @ u[linear]
    M = Q.T @ L
    for j in range(k-1):
        fw[cursor] = M[j]
        fw[cursor+1] = -M[j]
        vw[rows,cursor] = Q[:,j]
        vw[rows,cursor+1] = -Q[:,j]
        cursor += 2
    vb[rows] = P @ (c + v[:,linear] @ b[linear])

    residual = np.max(np.abs(Q @ M - L))
    print(name, "retained nonlinear:", n,
          "linear contrast dimensions:", k-1,
          "weight-factorization max residual:", residual)
    audit[name+"_linear_residual"] = np.array(residual)

assert cursor == 59
np.savez("/work/answer.npz", fc1_w=fw, fc1_b=fb, fc2_w=vw, fc2_b=vb)
np.savez("/work/algebra_audit.npz", **audit)
print("Used units:", cursor, "; padded units:", 60-cursor)
print("Maximum absolute submitted entry:",
      max(np.max(np.abs(t)) for t in (fw,fb,vw,vb)))

# These are generated images, not network activations or fitting data.
images = np.zeros((5,3,64,64), dtype=np.float32)
images[1] = -2.0
images[2] = 2.0
yy, xx = np.meshgrid(np.linspace(-2,2,64), np.linspace(-2,2,64), indexing="ij")
images[3,0] = xx
images[3,1] = yy
images[3,2] = (xx+yy)/2
images[4] = np.random.default_rng(2026).uniform(-2,2,(3,64,64))
np.save("/work/synthetic_checks.npy", images)
