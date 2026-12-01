# WHY: Create candidate using pseudoinverse of M^T applied to W2 and b2.
import numpy as np

M = W['mislabel_matrix']
MT_pinv = np.linalg.pinv(M.T)
print("MT_pinv:\n", MT_pinv)

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
W2_new = MT_pinv @ fc2_w
b2_new = MT_pinv @ fc2_b

print("W2_new row norms:", np.linalg.norm(W2_new, axis=1))
print("b2_new:", b2_new)

delta_W = W2_new - fc2_w
delta_b = b2_new - fc2_b

U2 = np.eye(12)
V2 = np.concatenate([delta_W, delta_b.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer_pinv.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved /work/answer_pinv.npz")
