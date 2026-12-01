# WHY: Regress one supplied weight tensor against another to inspect the folded-BN color-centering structure.
import numpy as np
D = np.load("/work/source_weights.npz")
K, bias = D["conv1_w"], D["conv1_b"]
S = K.sum(axis=(2,3))
A = np.column_stack([-S, np.ones(32)])
theta = np.linalg.lstsq(A, bias, rcond=None)[0]
residual = bias - A @ theta
print("standardized color center:", theta[:3])
print("pixel-space color center:", .5 + .25*theta[:3])
print("common bias remainder:", theta[3])
print("bias residual RMS:", np.sqrt(np.mean(residual**2)))
print("residuals:", np.round(residual,4))
print("center uncertainty under scalar residual model:",
      np.sqrt(np.diag(np.linalg.inv(A.T@A))[:3]*np.sum(residual**2)/28))
print("camera pre-response center:",
      .5 + .25*(D["cam_gain"][0]*D["cam_mix"])@theta[:3])
np.savez("/work/weight_center.npz", center=theta[:3],
         bias_remainder=theta[3], residual=residual)
