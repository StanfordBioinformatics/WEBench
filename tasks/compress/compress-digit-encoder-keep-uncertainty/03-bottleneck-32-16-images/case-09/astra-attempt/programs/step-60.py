# WHY: Copy the selected, previously built and EXECUTE-tested factors into the required submission file.
import numpy as np, shutil, hashlib, json
from pathlib import Path
chosen="/work/c_e25_s100_mix80.npz"
answer="/work/answer.npz"
shutil.copyfile(chosen,answer)
p=np.load(answer)
assert set(p.files)=={"U","V"}
assert p["U"].shape==(128,32) and p["V"].shape==(32,64)
assert p["U"].dtype==np.float64 and p["V"].dtype==np.float64
assert all(np.isfinite(p[k]).all() and np.max(np.abs(p[k]))<=1e6 for k in p.files)
assert Path(chosen).read_bytes()==Path(answer).read_bytes()
print("Selected:",chosen)
print("U max magnitude:",np.max(np.abs(p["U"])))
print("V max magnitude:",np.max(np.abs(p["V"])))
print("Weight product numerical rank:",np.linalg.matrix_rank(p["U"]@p["V"]))
print("SHA256:",hashlib.sha256(Path(answer).read_bytes()).hexdigest())
print("Saved:",answer)
