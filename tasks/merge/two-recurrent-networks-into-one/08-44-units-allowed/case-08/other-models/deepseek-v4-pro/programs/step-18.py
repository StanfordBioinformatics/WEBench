# WHY: Compute a data-free importance score for each unit based on weight norms, and prepare to build candidate merged network.
import numpy as np

src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']
A_W_hh = src['A_W_hh']
A_b_ih = src['A_b_ih']
A_b_hh = src['A_b_hh']
A_V = src['A_V']
A_c = src['A_c']
B_W_ih = src['B_W_ih']
B_W_hh = src['B_W_hh']
B_b_ih = src['B_b_ih']
B_b_hh = src['B_b_hh']
B_V = src['B_V']
B_c = src['B_c']

def unit_importance(W_hh, V):
    H = W_hh.shape[1]
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:]
    imp = np.zeros(H)
    for j in range(H):
        # column j of each gate matrix
        imp[j] = (np.sum(W_hr[:, j]**2) + np.sum(W_hz[:, j]**2) + np.sum(W_hn[:, j]**2) 
                  + np.sum(V[:, j]**2))
    return imp

A_imp = unit_importance(A_W_hh, A_V)
B_imp = unit_importance(B_W_hh, B_V)

A_order = np.argsort(-A_imp)
B_order = np.argsort(-B_imp)

print("A top 30 units by weight-norm importance:")
for i in range(30):
    idx = A_order[i]
    print(f"  {idx}: imp={A_imp[idx]:.6f}")
print("\nB top 30 units by weight-norm importance:")
for i in range(30):
    idx = B_order[i]
    print(f"  {idx}: imp={B_imp[idx]:.6f}")

# Save the orderings for later use
np.savez('/work/importance.npz', A_imp=A_imp, A_order=A_order, B_imp=B_imp, B_order=B_order)
