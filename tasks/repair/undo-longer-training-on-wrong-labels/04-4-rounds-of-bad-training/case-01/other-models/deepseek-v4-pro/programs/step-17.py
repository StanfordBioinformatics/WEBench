# WHY: Compute statistics of attn_q.
import numpy as np
attn_q = W['attn_q']
print("attn_q mean:", np.mean(attn_q), "std:", np.std(attn_q))
print("min:", np.min(attn_q), "max:", np.max(attn_q))
