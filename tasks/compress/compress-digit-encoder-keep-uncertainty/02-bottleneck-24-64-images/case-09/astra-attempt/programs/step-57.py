# WHY: Select an already-built, evaluated candidate and copy it unchanged into the required submission file.
import numpy as np, shutil, json, hashlib
from pathlib import Path
chosen="/work/c11_decodermetric.npz"
destination="/work/answer.npz"
shutil.copyfile(chosen,destination)
with np.load(destination) as z:
    assert set(z.files)=={"U","V"}
    assert z["U"].shape==(128,24) and z["V"].shape==(24,64)
    assert z["U"].dtype==np.float64 and z["V"].dtype==np.float64
    assert np.isfinite(z["U"]).all() and np.isfinite(z["V"]).all()
    assert np.max(np.abs(z["U"]))<=1e6 and np.max(np.abs(z["V"]))<=1e6
    print("Shapes:",z["U"].shape,z["V"].shape)
    print("Maximum absolute entries:",abs(z["U"]).max(),abs(z["V"]).max())
    print("Product rank:",np.linalg.matrix_rank(z["U"]@z["V"]))
assert Path(chosen).read_bytes()==Path(destination).read_bytes()
print("Submission is byte-identical to evaluated c11_decodermetric.")
print("SHA256:",hashlib.sha256(Path(destination).read_bytes()).hexdigest())
