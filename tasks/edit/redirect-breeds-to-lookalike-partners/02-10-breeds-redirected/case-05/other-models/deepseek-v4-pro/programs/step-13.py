# WHY: Check if b + 0.5*a*||w||^2 is constant across classes, to validate isotropic Gaussian assumption.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
a = 0.04
norms2 = np.sum(fc2_w**2, axis=1)
const_est = fc2_b + 0.5 * a * norms2
print("b + 0.5*a*||w||^2 per class:")
for i in range(20):
    print(f"  {i:2d}: {const_est[i]:.4f}")
print(f"Mean: {np.mean(const_est):.4f}, Std: {np.std(const_est):.4f}")

# Also compute with a from regression (the one we got earlier: a=0.0400, c=0.0253)
# That regression was b = a * (-0.5 ||w||^2) + c, so b + 0.5*a*||w||^2 = c.
# Let's check the residuals.
a2 = 0.0400
c2 = 0.0253
pred_b = -0.5 * a2 * norms2 + c2
resid = fc2_b - pred_b
print("\nResiduals from regression (b - (-0.5*a*||w||^2 + c)):")
for i in range(20):
    print(f"  {i:2d}: {resid[i]:.4f}")
print(f"Std of residuals: {np.std(resid):.4f}")
