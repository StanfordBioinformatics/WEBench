# WHY: Write the selected analytical adaptation in the required schema,
# preserving every source array except the first two convolution kernels.
import numpy as np
z=np.load("/work/source_weights.npz")
d=np.load("/work/norm_preserving_operator_designs.npz")
names=[
    "conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
    "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
    "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"
]
answer={name:np.array(z[name],dtype=np.float64,copy=True) for name in names}
answer["conv1_w"]=np.array(d["conv1_w"],dtype=np.float64,copy=True)
answer["conv2_w"]=np.array(d["conv2_w_0.25"],dtype=np.float64,copy=True)
for name,a in answer.items():
    assert a.shape==z[name].shape
    assert a.dtype==np.float64
    assert np.all(np.isfinite(a))
    assert np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**answer)
print("Saved /work/answer.npz")
print("Arrays:",len(answer),"parameters:",sum(a.size for a in answer.values()))
print("Maximum magnitude:",max(np.max(np.abs(a)) for a in answer.values()))
print("Changed arrays:",[name for name in names if not np.array_equal(answer[name],z[name])])
print("Maximum spatial-sum changes:",
      {name:float(np.max(np.abs(answer[name].sum((-2,-1))-z[name].sum((-2,-1)))))
       for name in ("conv1_w","conv2_w")})
