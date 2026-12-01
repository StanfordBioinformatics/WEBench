# WHY: Recompute the normal-family C_norm and the mixture C_mix (45x46, correct orientation) from the accumulated statistics, then average the three family Cs into C_avg and build the final candidates. Pure weight algebra; no network run.
import numpy as np, os
d0 = np.load('/work/_public.npz')
S = np.asarray(d0['conv1_w'],float).reshape(32,45); Sb = np.asarray(d0['conv1_b'],float)
base = {k: np.asarray(d0[k],float) for k in ['conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}
st = np.load('/work/design_state.npz')
Sxx = st['Sxx']; Sxz = st['Sxz']
C_norm = np.linalg.solve(Sxx + 1e-6*np.trace(Sxx)/46*np.eye(46), Sxz).T   # [45,46]
C_broad = np.load('/work/C_broad.npy'); C_breed = np.load('/work/C_breed.npy')
print('shapes', C_norm.shape, C_broad.shape, C_breed.shape)
C_avg = (C_norm + C_broad + C_breed)/3.0
np.save('/work/C_avg.npy', C_avg)
def build(C, name):
    N = Sxx[45,45]; EX = Sxx[:45,45]/N; EZ = Sxz[45,:]/N
    mhat = C[:,45] + C[:,:45]@EX
    bc = C[:,45] + EZ - mhat
    W1 = S@C[:,:45]; b1 = Sb + S@bc
    np.savez('/work/%s.npz'%name, conv1_w=W1.reshape(32,3,3,5), conv1_b=b1, **base)
    print('%s saved |w|max %.3f |b|max %.3f' % (name, np.abs(W1).max(), np.abs(b1).max()))
build(C_avg, 'cand8_avg')
build(C_breed, 'cand8_breedcopy')
build(C_broad, 'cand8_broadcopy')
print('C differences: norm-broad %.4f, norm-breed %.4f, broad-breed %.4f' % (
    np.abs(C_norm-C_broad).mean(), np.abs(C_norm-C_breed).mean(), np.abs(C_broad-C_breed).mean()))
