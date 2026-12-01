# WHY: Finalize the analytically designed candidate and verify its tensors
# without executing a network.
import numpy as np
names=[
 "conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
 "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
 "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
candidate=np.load("/work/rownorm.npz")
answer={k:np.array(candidate[k],dtype=np.float64) for k in names}
for k in names:
    assert answer[k].shape==np.asarray(W[k]).shape
    assert np.isfinite(answer[k]).all()
    assert np.max(np.abs(answer[k]))<=1e6
    if k not in ("conv1_w","conv1_b"):
        assert np.array_equal(answer[k],np.asarray(W[k]))
np.savez("/work/answer.npz",**answer)
print("Saved /work/answer.npz")
print("Arrays:",len(answer),"parameters:",sum(a.size for a in answer.values()))
print("Changed arrays:",[k for k in names if not np.array_equal(answer[k],np.asarray(W[k]))])
print("conv1 weight range:",answer["conv1_w"].min(),answer["conv1_w"].max())
print("conv1 bias range:",answer["conv1_b"].min(),answer["conv1_b"].max())
print("All arrays float64, finite, within limits.")
