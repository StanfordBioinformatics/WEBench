# WHY: Copy the selected, unchanged prebuilt candidate into the required submission file.
import numpy as np, shutil
src="/work/c11_rowmetric.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
z=np.load(dst)
assert set(z.files)=={"U","V"}
assert z["U"].shape==(128,32) and z["V"].shape==(32,64)
for key in z.files:
    assert z[key].dtype==np.float64
    assert np.all(np.isfinite(z[key]))
    assert np.max(np.abs(z[key]))<=1e6
s=np.load("/work/source_arrays.npz")
st=np.load("/work/input_stats.npz")
print("Submitted factors:",z["U"].shape,z["V"].shape)
print("Maximum entry magnitude:",max(np.abs(z["U"]).max(),np.abs(z["V"]).max()))
print("Mean-product preservation error:",
      np.linalg.norm((z["U"]@z["V"]-s["W"])@st["mean"]))
print("Byte-identical to prebuilt candidate:",
      open(src,"rb").read()==open(dst,"rb").read())
