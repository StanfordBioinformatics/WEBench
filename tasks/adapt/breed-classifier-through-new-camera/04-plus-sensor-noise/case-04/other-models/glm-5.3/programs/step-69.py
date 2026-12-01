# WHY: Build a robust final candidate: average the restoration matrices fit on different photo-family priors (normal structured, broadened, breed-signature, mixture), then compose with the source conv1 weights (pure weight algebra). Also build 3 nearby variants (averaging subsets / the mixture C alone with mean-matching bias) as pre-declared alternates. No network run.
import numpy as np
d0 = np.load('/work/_public.npz')
S = np.asarray(d0['conv1_w'],float).reshape(32,45); Sb = np.asarray(d0['conv1_b'],float)
base = {k: np.asarray(d0[k],float) for k in ['conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}
Cn = np.load('/work/C_lsq.npy')        # normal family (45x46)
Cb = np.load('/work/C_broad.npy')
Cd = np.load('/work/C_breed.npy')
Cm = np.load('/work/C_mix.npy') if __import__('os').path.exists('/work/C_mix.npy') else None
print('shapes', Cn.shape, Cb.shape, Cd.shape, None if Cm is None else Cm.shape)
Cs = [Cn, Cb, Cd] + ([Cm] if Cm is not None else [])
C_avg = np.mean(Cs, axis=0)
np.save('/work/C_avg.npy', C_avg)
def build(C, name):
    # mean-matched bias using the normal-family moments (representative)
    st = np.load('/work/design_state.npz')
    Sxx = st['Sxx']; Sxz = st['Sxz']
    N = Sxx[45,45]; EX = Sxx[:45,45]/N; EZ = Sxz[45,:]/N
    mhat = C[:,45] + C[:,:45]@EX
    bc = C[:,45] + EZ - mhat
    W1 = S@C[:,:45]; b1 = Sb + S@bc
    np.savez('/work/%s.npz'%name, conv1_w=W1.reshape(32,3,3,5), conv1_b=b1, **base)
    print('%s saved |w|max %.3f |b|max %.3f' % (name, np.abs(W1).max(), np.abs(b1).max()))
build(C_avg, 'cand8_avg')
build(Cm if Cm is not None else C_avg, 'cand8_mix')
# alternate: average of normal+broad only
build(np.mean([Cn,Cb],axis=0), 'cand8_nb')
