# WHY: Compute algebraic associations between output directions and early filters.
# These are weight products, not activations or predictions for an input.
import numpy as np
w = W
C = {}
for i in [1,2,3,5,6]:
    C[i] = np.asarray(w[f"conv{i}_w"]).sum(axis=(2,3))
C[4] = np.eye(96)
for g in range(4):
    C[4][24*g:24*(g+1),24*g:24*(g+1)] += w["conv4_w"][24*g:24*(g+1)].sum(axis=(2,3))
H = w["fc2_w"] @ w["fc1_w"]
print("Output-direction correlations in final feature space:\n", np.round(np.corrcoef(H), 3))
print("Linear, spatially summed RGB associations:")
D = H.copy()
for i in [6,5,4,3,2,1]:
    D = D @ C[i]
print(np.round(D, 3))
print("Conv1 RGB sums, channel norms and biases:")
for k in range(32):
    print(k, np.round(C[1][k], 3), round(float(np.linalg.norm(w["conv1_w"][k])),3),
          round(float(w["conv1_b"][k]),3))
# Positive, negative and signed path summaries are separate weight-only diagnostics.
for mode in ["signed", "positive"]:
    D = H - H.mean(axis=0)
    if mode == "positive": D = np.maximum(D, 0)
    for i in [6,5,4,3,2]:
        D = D @ C[i]
        if mode == "positive": D = np.maximum(D,0)
    D /= np.linalg.norm(D,axis=1,keepdims=True)
    print(mode, "normalized early-filter associations:")
    print(np.round(D,2))
    print(mode, "RGB association:", np.round(D @ C[1],3))
np.savez("/work/algebraic_head.npz", H=H)
