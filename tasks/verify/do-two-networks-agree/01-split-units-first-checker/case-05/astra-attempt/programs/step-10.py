# WHY: Save the already-constructed LP witness confirmed by EXECUTE pass 3; no network is evaluated here.
import numpy as np
x = np.load("/work/difference_batch1.npy")[5].astype(np.float64)
assert x.shape == (16,) and np.all(np.abs(x) <= 1)
answer = {
    "verdict": np.array([0.0],dtype=np.float64),
    "x": x,
    "a_kind": np.zeros((3,256),dtype=np.float64),
    "a_group": np.zeros((3,256),dtype=np.float64),
    "a_scale": np.ones((3,256),dtype=np.float64),
    "b_kind": np.zeros((3,256),dtype=np.float64),
    "b_group": np.zeros((3,256),dtype=np.float64),
    "b_scale": np.ones((3,256),dtype=np.float64),
}
np.savez("/work/answer.npz",**answer)
np.save("/work/final_witness.npy",x[None,:])
np.set_printoptions(precision=17)
print("x =",x)
print("Pass 3 measured outputs:",-516.4621940087126,-517.5263243148474)
print("Measured absolute gap:",abs(-516.4621940087126-(-517.5263243148474)))
print("Saved /work/answer.npz")
