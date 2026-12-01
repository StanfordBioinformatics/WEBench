# WHY: Load source arrays and examine their properties
import numpy as np
data = np.load('/work/_public.npz')
A_W_ih = data['A_W_ih']  # (192,8)
A_W_hh = data['A_W_hh']  # (192,64)
A_b_ih = data['A_b_ih']  # (192,)
A_b_hh = data['A_b_hh']  # (192,)
A_V = data['A_V']        # (4,64)
A_c = data['A_c']        # (4,)
B_W_ih = data['B_W_ih']
B_W_hh = data['B_W_hh']
B_b_ih = data['B_b_ih']
B_b_hh = data['B_b_hh']
B_V = data['B_V']
B_c = data['B_c']

# Print shapes and some stats
print("A_W_ih shape:", A_W_ih.shape)
print("A_W_hh shape:", A_W_hh.shape)
print("A_V shape:", A_V.shape)

# Check if weights are similar
print("Frobenius norm of A_W_ih - B_W_ih:", np.linalg.norm(A_W_ih - B_W_ih))
print("Frobenius norm of A_W_hh - B_W_hh:", np.linalg.norm(A_W_hh - B_W_hh))
print("Frobenius norm of A_V - B_V:", np.linalg.norm(A_V - B_V))

# Check rank of V matrices
U_A, s_A, Vt_A = np.linalg.svd(A_V, full_matrices=False)
U_B, s_B, Vt_B = np.linalg.svd(B_V, full_matrices=False)
print("Singular values of A_V:", s_A)
print("Singular values of B_V:", s_B)
