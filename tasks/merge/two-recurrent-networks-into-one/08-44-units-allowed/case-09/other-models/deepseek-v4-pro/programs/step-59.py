# WHY: Check rank of W_hn for A and B.
import numpy as np
A_W_hh = W['A_W_hh']
B_W_hh = W['B_W_hh']
A_W_hn = A_W_hh[128:192, :]
B_W_hn = B_W_hh[128:192, :]
print("Rank of A_W_hn:", np.linalg.matrix_rank(A_W_hn))
print("Rank of B_W_hn:", np.linalg.matrix_rank(B_W_hn))
U, s, Vt = np.linalg.svd(A_W_hn, full_matrices=False)
print("A_W_hn singular values top 10:", s[:10])
print("A_W_hn singular values bottom 10:", s[-10:])
U, s, Vt = np.linalg.svd(B_W_hn, full_matrices=False)
print("B_W_hn singular values top 10:", s[:10])
print("B_W_hn singular values bottom 10:", s[-10:])
