# WHY: Freeze the selected prebuilt candidate and validate its fixed, moment-only
# construction on held-out calibration folds. No returned behavior determines weights.
import numpy as np
import shutil, hashlib

shutil.copyfile("/work/masked.npz", "/work/answer.npz")
S = np.load("/work/source_arrays.npz")
A, X = S["W"], S["X_cal"]
H = np.load("/work/design_matrices.npz")["H"]
G = H + np.diag(np.diag(H))
G /= np.trace(G)/128
ge, gb = np.linalg.eigh(G)
Gr = (gb*np.sqrt(ge))@gb.T
Gi = (gb*(1/np.sqrt(ge)))@gb.T
permutation = np.random.default_rng(9182).permutation(len(X))
folds = permutation.reshape(4,16)
np.save("/work/validation_indices.npy", folds)
for fold, ix in enumerate(folds):
    keep = np.ones(len(X),dtype=bool)
    keep[ix] = False
    Z = X[keep]
    n = len(Z)
    m = Z.mean(axis=0)
    cov = (Z.T@Z-n*np.outer(m,m))/(n-1)
    diag = np.diag(cov)
    off2 = np.sum(cov**2)-np.sum(diag**2)
    alpha = np.clip((np.trace(cov)**2+np.sum(cov**2)-2*np.sum(diag**2))
                    /((n-1)*off2),0,1)
    C = ((1-alpha)*cov + alpha*np.diag(diag)
         + np.outer(m,m) + np.eye(64)/(12*16**2))
    ce, cb = np.linalg.eigh(C)
    Cr = (cb*np.sqrt(np.maximum(ce,0)))@cb.T
    F = Gr@A@Cr
    q = Gr@(A@m)
    q /= np.linalg.norm(q)
    P, _, _ = np.linalg.svd(F-np.outer(q,q@F),full_matrices=False)
    T, _ = np.linalg.qr(np.column_stack([q,P[:,:31]]))
    Ap = Gi@T@(T.T@Gr@A)
    u, z, vt = np.linalg.svd(Ap,full_matrices=False)
    U = u[:,:32]*np.sqrt(z[:32])
    V = np.sqrt(z[:32,None])*vt[:32]
    np.savez(f"/work/validation_{fold}.npz", U=U, V=V)
    np.save(f"/work/validation_inputs_{fold}.npy", X[ix])
    print("diagnostic fold", fold, "moment sample count", n, "shrinkage", alpha)
with np.load("/work/answer.npz") as out:
    assert set(out.files)=={"U","V"}
    assert out["U"].shape==(128,32) and out["V"].shape==(32,64)
    for key in out.files:
        assert out[key].dtype==np.float64
        assert np.all(np.isfinite(out[key]))
        assert np.max(np.abs(out[key]))<=1e6
print("Frozen answer SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
