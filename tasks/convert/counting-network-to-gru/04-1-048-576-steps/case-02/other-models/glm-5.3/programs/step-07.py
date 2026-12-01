# WHY: Determine whether the source uses W (row reads) or W^T (column reads) by checking the recurrence against the dumped states; then print each unit's input set under the correct convention.
import numpy as np
z = np.load('/work/_public.npz'); W,U,b,V,c = z['W'],z['U'],z['b'],z['V'],z['c']
d = np.load('/work/pass_1.npz'); H = d['source__state']; X = np.load('/work/inputs_rand8x512.npy')
k,T,n = H.shape
# build full state with h_0 = 0
Hf = np.zeros((k,T+1,n)); Hf[:,1:,:] = H
# candidate preactivations for both conventions
pre_row = np.einsum('ij,ktj->kti', W, Hf[:,:T,:]) + np.einsum('ij,ktj->kti', U, X) + b
pre_col = np.einsum('ji,ktj->kti', W, Hf[:,:T,:]) + np.einsum('ij,ktj->kti', U, X) + b
h_pred_row = np.maximum(pre_row, 0); h_pred_col = np.maximum(pre_col, 0)
err_row = np.abs(h_pred_row - H).max(); err_col = np.abs(h_pred_col - H).max()
print("row-conv max err:", err_row, " col-conv max err:", err_col)
conv = 'row' if err_row < err_col else 'col'
print("convention:", conv)
Wu = W if conv=='row' else W.T
print("=== unit input sets (correct convention) ===")
for i in range(n):
    nz = np.nonzero(Wu[i])[0]
    print("unit %2d b=%-12g U=%-28s reads: %s" % (i, b[i], str(np.array2string(U[i],precision=8)), [(int(j), float(Wu[i,j])) for j in nz]))
