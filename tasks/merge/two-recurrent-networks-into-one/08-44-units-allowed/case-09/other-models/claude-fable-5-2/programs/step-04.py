# WHY: weights-only modal analysis of the shared 16-mode linear filter: per-mode input-channel coupling and readout strength by consumer group, to decide how 2 state dimensions can be saved
import numpy as np, scipy.linalg as sl
np.set_printoptions(precision=3, suppress=True, linewidth=250)
J = np.load('/work/joint16.npz'); Fr, Gr, Cr = J['Fr'], J['Gr'], J['Cr']
S = {p: dict(np.load('/work/lin_'+p+'.npz')) for p in 'AB'}
nNA = len(S['A']['N']); nNB = len(S['B']['N'])
lam, X = np.linalg.eig(Fr)
order = np.argsort(-np.abs(lam)); lam = lam[order]; X = X[:, order]
Xi = np.linalg.inv(X)
Gm = Xi@Gr            # modal input coupling (16 x 9), last col = constant
Cm = Cr@X             # modal readout
rowsA_P = slice(0, 3*nNA); rowsA_V = slice(3*nNA, 3*nNA+4); rowsB_P = slice(3*nNA+4, 3*nNA+4+3*nNB); rowsB_V = slice(3*nNA+4+3*nNB, 3*nNA+8+3*nNB)
print('mode  lambda            |input coupling| per channel 0..7, const        | readout norms: A_P, A_V, B_P, B_V')
for i in range(16):
    # normalise so that the mode's input-coupling row has unit norm (put scale into readout)
    sc = np.linalg.norm(Gm[i, :8])
    print(i, np.round(lam[i], 4), np.abs(Gm[i])/sc, '|', np.round([np.linalg.norm(Cm[rowsA_P, i])*sc, np.linalg.norm(Cm[rowsA_V, i])*sc, np.linalg.norm(Cm[rowsB_P, i])*sc, np.linalg.norm(Cm[rowsB_V, i])*sc], 3))
# DC gain per channel of the readouts, and the constant-offset contribution
DC = Cr@np.linalg.solve(np.eye(16)-Fr, Gr)
print('DC gain column norms (ch0..7, const):')
for nm, rs in (('A_P', rowsA_P), ('A_V', rowsA_V), ('B_P', rowsB_P), ('B_V', rowsB_V)):
    print(nm, np.linalg.norm(DC[rs], axis=0))
print('A_V DC gain'); print(DC[rowsA_V]); print('B_V DC gain'); print(DC[rowsB_V])
# first Markov parameter (instantaneous gain from x_t to readout at t)
M0 = Cr@Gr
print('instantaneous gain column norms A_V', np.linalg.norm(M0[rowsA_V], axis=0), 'B_V', np.linalg.norm(M0[rowsB_V], axis=0))
# rank structure of input coupling by channel: per channel, dimension of reachable subspace
for ch in range(9):
    K = [Gr[:, ch:ch+1]]
    for j in range(15): K.append(Fr@K[-1])
    K = np.hstack(K); sv = np.linalg.svd(K, compute_uv=False)
    print('channel', ch, 'reachable-subspace singular values (rel)', np.round(sv/sv[0], 6))
