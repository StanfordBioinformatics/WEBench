# WHY: weights-only: build the joint minimal (balanced) realization of the shared linear filter, express both sources' nonlinear-unit readouts in common coordinates, and look for shared or redundant nonlinear units between A and B
import numpy as np, scipy.linalg as sl
np.set_printoptions(precision=3, suppress=True, linewidth=250)
H = 64
S = {p: dict(np.load('/work/lin_'+p+'.npz')) for p in 'AB'}
FA, FB = S['A']['F'], S['B']['F']
nA, nB = FA.shape[0], FB.shape[0]
F = sl.block_diag(FA, FB)
G = np.hstack([np.vstack([S['A']['Gx'], S['B']['Gx']]), np.r_[S['A']['g0'], S['B']['g0']][:, None]])
CA = np.vstack([S['A']['P'], S['A']['VL']]); CB = np.vstack([S['B']['P'], S['B']['VL']])
C = sl.block_diag(CA, CB)
Wc = sl.solve_discrete_lyapunov(F, G@G.T); Wo = sl.solve_discrete_lyapunov(F.T, C.T@C)
def psd_sqrt(M):
    w, U = np.linalg.eigh((M+M.T)/2); w = np.clip(w, 0, None); return U*np.sqrt(w)
Sc = psd_sqrt(Wc); Ro = psd_sqrt(Wo).T
U, sv, Vt = np.linalg.svd(Ro@Sc)
print('HSV', sv[:20])
k = 16
T = Sc@Vt[:k].T/np.sqrt(sv[:k]); Ti = (U[:, :k]/np.sqrt(sv[:k])).T@Ro
Fr = Ti@F@T; Gr = Ti@G; Cr = C@T
print('check Ti T = I', np.abs(Ti@T-np.eye(k)).max())
# verify exactness of the reduction via Markov parameters C F^j G (weights-only identity check)
err = 0; ref = 0; M1 = G.copy(); M2 = Gr.copy()
for j in range(200):
    a = C@M1; b = Cr@M2; err = max(err, np.abs(a-b).max()); ref = max(ref, np.abs(a).max()); M1 = F@M1; M2 = Fr@M2
print('Markov param max abs err', err, 'ref', ref)
print('eig Fr', np.sort_complex(np.linalg.eigvals(Fr)))
np.savez('/work/joint16.npz', Fr=Fr, Gr=Gr, Cr=Cr, sv=sv)
# split Cr rows
nNA = len(S['A']['N']); nNB = len(S['B']['N'])
CrA = Cr[:3*nNA+4]; CrB = Cr[3*nNA+4:]
PA = CrA[:3*nNA].reshape(3, nNA, k); VA = CrA[3*nNA:]
PB = CrB[:3*nNB].reshape(3, nNB, k); VB = CrB[3*nNB:]
# compare r,z,n readout rows between A's and B's nonlinear units: cosine similarity
def cos(a, b):
    a = a/np.linalg.norm(a, axis=1, keepdims=True); b = b/np.linalg.norm(b, axis=1, keepdims=True); return a@b.T
for g, gn in enumerate('rzn'):
    wa = np.hstack([W['A_W_ih'][g*H+S['A']['N']], PA[g]]); wb = np.hstack([W['B_W_ih'][g*H+S['B']['N']], PB[g]])
    cs = cos(PA[g], PB[g])
    print('gate', gn, 'max |cos| of q-readout rows A vs B per A unit', np.abs(cs).max(1))
    cs2 = cos(W['A_W_ih'][g*H+S['A']['N']], W['B_W_ih'][g*H+S['B']['N']])
    print('gate', gn, 'max |cos| of W_ih rows A vs B per A unit', np.abs(cs2).max(1))
for p in 'AB':
    N = S[p]['N']; Whh = W[p+'_W_hh']; Wih = W[p+'_W_ih']
    print('=====', p, 'N units', N)
    for g, gn in enumerate('rzn'):
        print('W_h%s[N,N]' % gn); print(Whh[g*H:(g+1)*H][np.ix_(N, N)])
    for g, gn in enumerate('rzn'):
        print('W_i%s[N]' % gn); print(Wih[g*H+N])
    print('V[:,N]'); print(W[p+'_V'][:, N])
    print('b_ih r', W[p+'_b_ih'][N], '\nb_hh r', W[p+'_b_hh'][N]); print('b_ih z', W[p+'_b_ih'][H+N], '\nb_hh z', W[p+'_b_hh'][H+N]); print('b_ih n', W[p+'_b_ih'][2*H+N], '\nb_hh n', W[p+'_b_hh'][2*H+N])
