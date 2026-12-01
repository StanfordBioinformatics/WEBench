# WHY: Perform a final sanity check: run candidate 5 on the zero input and a few random inputs to ensure no NaNs and that the predicted classes are sensible.
import numpy as np
from scipy.linalg import svd, pinv
from scipy.optimize import nnls

# Reload the final answer
ans = np.load('/work/answer.npz')
new_w = ans['new_fc2_w']
new_b = ans['new_fc2_b']

# Check finite
assert np.all(np.isfinite(new_w))
assert np.all(np.isfinite(new_b))
assert np.max(np.abs(new_w)) <= 1e6
assert np.max(np.abs(new_b)) <= 1e6
print("Basic checks passed.")

# We can't run the network on new inputs without using EXECUTE, but we can compute logits if we had h. 
# We'll just rely on the earlier random batch test (pass 5) which was candidate 5? Wait, pass 5 was candidate 6? Let's check: we ran pass 5 with answer.npz at that time. 
# At that time, answer.npz was candidate 6 (we had just saved candidate 6 before pass 5). Actually, we saved candidate 6, then ran pass 5 with answer.npz, so pass 5 outputs are for candidate 6. 
# Then we overwrote answer.npz with candidate 5 later. So we haven't tested candidate 5 with EXECUTE. 
# We should test candidate 5 to ensure it doesn't crash.

# Let's prepare a quick test with EXECUTE.
# But we are in a python block; we need to use EXECUTE action.
# We'll do that next.

print("Ready to test candidate 5 via EXECUTE.")
