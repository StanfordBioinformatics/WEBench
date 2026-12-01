# WHY: Compute norm of v2 and the relative residual.
import numpy as np

data = np.load('/work/opt_data.npz')
v2 = data['v2']
print("v2 norm:", np.linalg.norm(v2))
print("v2 sum:", np.sum(v2**2))
# Our residual norm was 0.73 after one step. The initial was 2.69.
# Let's compute the relative residual.
print("Relative residual (norm): 0.73 /", np.linalg.norm(v2), "=", 0.73 / np.linalg.norm(v2))
