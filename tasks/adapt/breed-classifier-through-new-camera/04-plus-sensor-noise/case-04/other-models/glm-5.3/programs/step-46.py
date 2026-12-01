# WHY: Build a pre-declared grid of candidates around the C_ls solution varying ridge strength (regularization of the MMSE restoration, i.e. prior confidence), keeping the same corrected mean handling. Pure weight algebra on the already-accumulated statistics.
import numpy as np
st = np.load('/work/design_state.npz')
Sxx = st['Sxx']; Sxz = st['Sxz']; Szz = st['Szz']
C_ls = st['C_ls']; C_ana = st['C_ana']
N = Sxx[45,45]
Sxxn = Sxx/N; Sxzn = Sxz/N; Szzn = Szz/N
EX = Sxxn[:45,45].copy(); EZ = Sxzn[45,:].copy()
SigmaX = Sxxn[:45,:45] - np.outer(EX,EX)
d0 = np.load('/work/_public.npz')
S = np.asarray(d0['conv1_w'],float).reshape(32,45); Sb = np.asarray(d0['conv1_b'],float)
base = {k: np.asarray(d0[k],float) for k in ['conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}
for rname, r in [('r1', 1e-6), ('r2', 1e-4), ('r3', 1e-3), ('r4', 1e-2)]:
    Cls = np.linalg.solve(Sxx + r*np.trace(Sxx)/46*np.eye(46), Sxz).T   # [45,46]
    mhat = Cls[:,45] + Cls[:,:45]@EX
    mu = EZ
    bc = Cls[:,45] + mu - mhat
    W1 = S@Cls[:,:45]; b1 = Sb + S@bc
    np.savez('/work/cand3_%s.npz'%rname, conv1_w=W1.reshape(32,3,3,5), conv1_b=b1, **base)
    print('cand3_%s saved |w|max %.3f |b|max %.3f' % (rname, np.abs(W1).max(), np.abs(b1).max()))
