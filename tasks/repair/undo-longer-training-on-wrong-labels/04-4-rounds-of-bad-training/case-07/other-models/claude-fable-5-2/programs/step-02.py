# WHY: Weights-only structure analysis: SVD of [fc1_w|fc1_b], its relation to the row space of fc2, the linearised readout Phi = fc2 @ [fc1|b1], and per-class statistics (row sums, norms, correlations) to locate the common-mode / transfer signature of the mislabel fine-tune.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']; M=d['M']
names = ['Birman','Bombay','BritSH','GrPyr','Havan','Persian','Ragdoll','RusBlue','Samoyed','Siamese','Sphynx','Wheaten']
sup = [0,5,6,4,8,11]; boost=[3,9]; unaf=[1,2,7,10]
Fa = np.hstack([F, b1[:,None]])
U,S,Vt = np.linalg.svd(Fa, full_matrices=False)
print('sing vals top 16:', S[:16])
# row space of G
Qg,_ = np.linalg.qr(G.T)   # 128x12
for r in [5,8,9,10,12]:
    Ur = U[:,:r]
    sv = np.linalg.svd(Qg.T @ Ur, compute_uv=False)
    print('r=%d principal cosines between top-r left sing. subspace of F and rowspace(G):'%r, sv)
# fraction of each left singular vector in rowspace(G)
print('fraction of each top left singular vector inside rowspace(G):', (np.linalg.norm(Qg.T @ U[:,:16], axis=0)**2))
# right singular vectors: sign consistency (common mode?)
for i in range(10):
    v = Vt[i,:128]
    print('right sv %d: sum %.3f, frac pos %.2f, bias comp %.3f, |v|1 %.2f' % (i, v.sum(), (v>0).mean(), Vt[i,128], np.abs(v).sum()))
# Linearised readout
Phi = G @ Fa   # 12 x 129
print('Phi row norms:', np.linalg.norm(Phi[:,:128],axis=1))
print('Phi row sums :', Phi[:,:128].sum(1))
print('Phi bias col :', Phi[:,128])
print('Phi frac pos :', (Phi[:,:128]>0).mean(1))
C = np.corrcoef(Phi[:,:128])
print('corr of Phi rows:\n', C)
K = G@G.T
Theta = np.linalg.solve(K, Phi)
print('Theta row norms:', np.linalg.norm(Theta[:,:128],axis=1))
print('Theta row sums :', Theta[:,:128].sum(1))
print('Theta bias col :', Theta[:,128])
print('corr of Theta rows:\n', np.corrcoef(Theta[:,:128]))
# coefficients of top singular components in G basis: U_r ~ G^T A
A = np.linalg.lstsq(G.T, U[:,:10]*S[:10], rcond=None)[0]   # 12 x 10 : loading of each class row on each singular component
print('loadings of scaled left singular vectors on fc2 rows (rows=class):')
for j in range(12):
    print('%8s'%names[j], A[j])
