# WHY: Recover local mean/covariance estimates from conv1 and BN1 weight equations.
import numpy as np
S = np.load("/work/source_weights.npz")
K = S["conv1_w"].reshape(96, 3, 4)
v = S["bn1_var"]
mu, *_ = np.linalg.lstsq(K.sum(axis=2), S["bn1_mean"], rcond=None)
mr = K.sum(axis=2) @ mu - S["bn1_mean"]
print("Inferred standardized RGB mean:", mu)
print("Corresponding pixel mean:", .5 + .25*mu)
print("BN mean equation residual RMS:", np.sqrt(np.mean(mr**2)))

H = .5*np.array([[1,1,1,1], [1,-1,1,-1], [1,1,-1,-1], [1,-1,-1,1.]])
Q = np.einsum("ocp,fp->ofc", K, H)
pairs = [(a,b) for a in range(3) for b in range(a,3)]
D = np.stack([Q[:,f,a]*Q[:,f,b]*(1 if a==b else 2)
              for f in range(4) for a,b in pairs], axis=1)
for mode in ["absolute", "relative"]:
    wt = np.ones_like(v) if mode=="absolute" else 1/np.maximum(v, .01)
    theta, *_ = np.linalg.lstsq(D*wt[:,None], v*wt, rcond=None)
    blocks = np.zeros((4,3,3))
    for f in range(4):
        for j,(a,b) in enumerate(pairs):
            blocks[f,a,b] = blocks[f,b,a] = theta[6*f+j]
    residual = D @ theta - v
    print("\n", mode, "fit")
    print("RMS absolute / relative residual:", np.sqrt(np.mean(residual**2)),
          np.sqrt(np.mean((residual/v)**2)))
    for f in range(4):
        print("Spatial mode", f, "covariance:\n", blocks[f])
        print("Eigenvalues:", np.linalg.eigvalsh(blocks[f]))
    np.savez("/work/moments_"+mode+".npz", blocks=blocks, mu=mu, H=H)
print("Relative-weighted equation condition:", np.linalg.cond(D/np.maximum(v,.01)[:,None]))
