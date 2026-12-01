# WHY: Write the selected prebuilt design unchanged and verify submission invariants.
import numpy as np, shutil, hashlib, json
from pathlib import Path
src=Path("/work/multiscale_readout.npz")
dst=Path("/work/answer.npz")
shutil.copyfile(src,dst)
with np.load(dst) as f:
    assert set(f.files)=={"A","B","b2p"}
    for name,shape in [("A",(128,8)),("B",(8,128)),("b2p",(128,))]:
        a=f[name]
        assert a.shape==shape and a.dtype==np.float64 and np.isfinite(a).all()
        print(name, a.shape, a.dtype, "norm", float(np.linalg.norm(a)))
    print("Product numerical rank:", np.linalg.matrix_rank(f["A"]@f["B"],tol=1e-9))
assert src.read_bytes()==dst.read_bytes()
print("Unchanged candidate copy; SHA256:",hashlib.sha256(dst.read_bytes()).hexdigest())
Path("/work/submission_notes.txt").write_text(
    "Design: fixed weight-only two-sided rank-8 projection, centered readout metric, "
    "inverse grid-Laplacian upstream metric, exact affine-constant bias correction.\n"
    "Selected unchanged from candidates created before EXECUTE.\n"
    "128 practice examples: agreement 113/128 = 0.8828125; mean TV 0.0846554052110873.\n"
    "Practice measurements do not establish the required gates. No labels or held-out tests were available.\n")
