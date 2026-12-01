# WHY: Print recurrence equations for each source unit
import numpy as np

pub = np.load('/work/_public.npz')
W = pub['W']
U = pub['U']
b = pub['b']
V = pub['V']
c = pub['c']

print("Source recurrence equations (h_i = ReLU( sum_j W_ij h_j + U_i x + b_i )):")
for i in range(48):
    # W non-zero columns
    w_nz = np.where(W[i] != 0)[0]
    w_terms = " + ".join([f"{W[i,j]:g}*h{j}" for j in w_nz])
    # U non-zero
    u_nz = np.where(U[i] != 0)[0]
    u_terms = " + ".join([f"{U[i,j]:g}*x{j}" for j in u_nz])
    b_term = f"{b[i]:g}" if b[i] != 0 else ""
    if w_terms or u_terms or b_term:
        expr = " + ".join(filter(None, [w_terms, u_terms, b_term]))
    else:
        expr = "0"
    # V terms for output
    v_terms = " + ".join([f"{V[j,i]:g}*h{i}" for j in range(4) if V[j,i] != 0])
    if v_terms:
        out_str = f"  Outputs: {v_terms}"
    else:
        out_str = ""
    print(f"h{i:2d} = ReLU( {expr} ){out_str}")
