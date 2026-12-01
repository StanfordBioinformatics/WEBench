# WHY: Determine kinds of unmatched B units in layer 1.
import numpy as np
B_W1 = W['B_W1']; B_b1 = W['B_b1']
unmatched_B = [17, 22, 30, 59, 63, 72, 74, 75, 79, 82, 85, 88, 102, 109, 114, 115, 120, 122, 127, 133, 136, 139, 140, 141, 152, 170, 177, 178, 186, 187, 191, 193, 200, 201, 202, 208, 209, 215, 217, 220, 223, 226, 227, 228, 229, 230, 231, 233, 236, 238, 241, 242, 243, 245, 250, 252, 254]
for i in unmatched_B:
    row = B_W1[i]; bias = B_b1[i]
    L = bias - np.sum(np.abs(row))
    U = bias + np.sum(np.abs(row))
    if U <= 0: kind = 0
    elif L >= 0: kind = 1
    else: kind = 2
    if kind in (0,1):
        print(f"B{i}: kind {kind}")
