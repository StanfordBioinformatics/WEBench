# WHY: Copy the selected, unchanged rank-32 candidate into the required submission file and validate its tensors.
import numpy as np, shutil, hashlib
src="/work/aug_r1.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
f=np.load(dst)
assert set(f.files)=={"U","V"}
assert f["U"].shape==(128,32) and f["V"].shape==(32,64)
for k in ["U","V"]:
    assert f[k].dtype==np.float64
    assert np.isfinite(f[k]).all()
    assert np.max(np.abs(f[k]))<=1e6
    print(k,f[k].shape,f[k].dtype,"max absolute entry",np.max(np.abs(f[k])))
w=np.load("/work/source_arrays.npz")["W"]
mean=np.load("/work/input_summary.npz")["mean"]
print("Product rank:",np.linalg.matrix_rank(f["U"]@f["V"]))
print("Mean-direction weight residual:",np.linalg.norm((w-f["U"]@f["V"])@mean))
print("Identical candidate file:",open(src,"rb").read()==open(dst,"rb").read())
print("SHA256:",hashlib.sha256(open(dst,"rb").read()).hexdigest())
