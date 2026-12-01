# WHY: Write the selected weight-only conversion in the required submission schema,
# and verify its shape, bounds, finiteness, DC conservation, and unchanged biases.
import numpy as np
k=np.load("/work/spectral_analysis.npz")["candidate"]
w=np.asarray(k.reshape(32,3,1,3),dtype=np.float64)
b=np.array(W["conv1_b"],dtype=np.float64,copy=True)
assert w.shape==(32,3,1,3) and b.shape==(32,)
assert np.isfinite(w).all() and np.isfinite(b).all()
assert np.max(np.abs(w))<=1e6 and np.max(np.abs(b))<=1e6
np.savez("/work/answer.npz",conv1_w=w,conv1_b=b)
with np.load("/work/answer.npz") as z:
    assert set(z.files)=={"conv1_w","conv1_b"}
    assert z["conv1_w"].dtype==np.float64
    assert z["conv1_b"].dtype==np.float64
    assert np.array_equal(z["conv1_b"],W["conv1_b"])
    print("shapes",z["conv1_w"].shape,z["conv1_b"].shape)
    print("max absolute weight",np.max(np.abs(z["conv1_w"])))
    print("max absolute bias",np.max(np.abs(z["conv1_b"])))
    print("maximum per-channel DC-sum error",
          np.max(np.abs(z["conv1_w"].sum((2,3))
                        -np.asarray(W["conv1_w"]).sum((2,3)))))
print("Saved /work/answer.npz. No EXECUTE passes were used.")
