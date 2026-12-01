# WHY: Check bytes at index of max
import numpy as np
idx = np.unravel_index(np.argmax(np.abs(W)), W.shape)
print(idx)
offset = (idx[0] * 42 + idx[1]) * 8
print(offset)
raw = W.tobytes()
print(raw[offset:offset+8])
# Also check the value via a different method: use tolist()
W_list = W.tolist()
print(W_list[idx[0]][idx[1]])
