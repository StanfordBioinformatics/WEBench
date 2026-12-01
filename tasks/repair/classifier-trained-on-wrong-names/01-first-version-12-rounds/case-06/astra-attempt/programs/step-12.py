# WHY: Verify the saved factors and bound magnitudes over the entire input domain, not at any specific input.
import numpy as np
ans=np.load("/work/answer.npz")
expected={"U1":(128,12),"V1":(129,12),"U2":(12,12),"V2":(129,12)}
assert set(ans.files)==set(expected)
for name,shape in expected.items():
    assert ans[name].shape==shape
    assert ans[name].dtype==np.float64
    assert np.isfinite(ans[name]).all()

upper=np.full(3,100.0)
bounds={}
for layer in range(1,7):
    K=np.abs(W[f"conv{layer}_w"]).sum(axis=(2,3))
    bias=np.abs(W[f"conv{layer}_b"])
    if layer==4:
        conv_upper=np.concatenate([
            K[24*k:24*(k+1)]@upper[24*k:24*(k+1)] for k in range(4)
        ])+bias
        upper=upper+conv_upper
    else:
        upper=K@upper+bias
    bounds[f"conv{layer}_relu_abs_upper"]=float(upper.max())
# Attention pooling is a convex combination of bounded nonnegative feature vectors.
bounds["attention_score_abs_upper"]=float(np.abs(W["attn_q"])@upper)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])+ans["U1"]@ans["V1"].T
B=np.column_stack([W["fc2_w"],W["fc2_b"]])+ans["U2"]@ans["V2"].T
head_upper=np.abs(A[:,:128])@upper+np.abs(A[:,-1])
logit_upper=np.abs(B[:,:128])@head_upper+np.abs(B[:,-1])
bounds["fc1_relu_abs_upper"]=float(head_upper.max())
bounds["logit_abs_upper"]=float(logit_upper.max())
assert all(np.isfinite(v) and v<np.finfo(np.float32).max for v in bounds.values())
for k,v in bounds.items():
    print(k,":",v)
print("Saved-factor schema, dtype, finiteness, and conservative magnitude bounds verified.")
print("No network executions or photograph accuracy tests were performed.")
