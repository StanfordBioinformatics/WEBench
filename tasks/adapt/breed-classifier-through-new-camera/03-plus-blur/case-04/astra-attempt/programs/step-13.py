# WHY: Write the chosen analytic first-layer adaptation and retain all deeper source weights.
import numpy as np
import hashlib
z=np.load("/work/original.npz")
p=np.load("/work/weight_prior.npz")
c=np.load("/work/regularized_color_inverse.npz")
j=np.load("/work/joint_borders.npz")
names=[
    "conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
    "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
    "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"
]
answer={name:np.array(z[name],dtype=np.float64,copy=True) for name in names}
K=z["conv1_w"].reshape(32,45)
L=j["kernels"]*j["scale"][:,None]
source_center=np.kron(p["mean"],p["vbar"])
camera_center=np.kron(c["mean_camera"],p["vbar"])
answer["conv1_w"]=L.reshape(z["conv1_w"].shape).astype(np.float64)
answer["conv1_b"]=(z["conv1_b"]+K@source_center-L@camera_center).astype(np.float64)
for name in names:
    assert answer[name].shape==z[name].shape
    assert answer[name].dtype==np.float64
    assert np.isfinite(answer[name]).all()
    assert np.max(np.abs(answer[name]))<=1e6
np.savez("/work/answer.npz",**answer)
print("Written /work/answer.npz")
print("conv1 weight range",answer["conv1_w"].min(),answer["conv1_w"].max())
print("conv1 bias range",answer["conv1_b"].min(),answer["conv1_b"].max())
print("Deeper arrays unchanged:",all(np.array_equal(answer[n],z[n]) for n in names[2:]))
print("Total parameters:",sum(a.size for a in answer.values()))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
