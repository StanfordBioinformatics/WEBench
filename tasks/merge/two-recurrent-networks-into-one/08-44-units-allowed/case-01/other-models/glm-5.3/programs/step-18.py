# WHY: Validate the reservoir linearization against pass_1 actual states (free diagnostic), and
# set up the merged-realization machinery with consistent definitions. If the linearization is
# accurate to ~1e-5 relative, the reservoir can be replaced by an exact 16-dim shared linear
# subsystem, and the merged GRU needs 16+16+16 = 48 units at most; I then check per-group
# (A/B gates and outputs) whether truncating the shared subsystem to 12 dims suffices, or whether
# dropping weakly-read core units (16 -> 14) is better.
import numpy as np
import scipy.linalg as sla

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}
def sigm(u): return 1/(1+np.exp(-u))

RS = {}
for s in ['A','B']:
    Wih=D[f'{s}_W_ih']; Whh=D[f'{s}_W_hh']; bih=D[f'{s}_b_ih']; bhh=D[f'{s}_b_hh']
    core = np.where(np.linalg.norm(Whh[:64],axis=1)>0)[0]
    non = np.setdiff1d(np.arange(64), core)
    Z = sigm(bih[64:128][non]+bhh[64:128][non]); R = sigm(bih[:64][non]+bhh[:64][non])
    A = np.diag(Z) + ((1-Z)*R)[:,None]*Whh[128:][np.ix_(non,non)]
    B = (1-Z)[:,None]*Wih[128:][non]
    d = (1-Z)*(bih[128:][non] + R*bhh[128:][non])
    M = np.vstack([Whh[:64][np.ix_(core,non)], Whh[64:128][np.ix_(core,non)],
                   Whh[128:][np.ix_(core,non)], D[f'{s}_V'][:,non]])
    RS[s] = dict(A=A,B=B,d=d,M=M,core=core,non=non)

dd = np.load('/work/pass_1.npz')
X = np.load('/work/inputs.npy')
for s in ['A','B']:
    non = RS[s]['non']
    h = dd[f'{s}__state'][0,:,non].T
    x = X[0]
    st = np.zeros(48); errs = []
    for t in range(256):
        st = RS[s]['A']@st + RS[s]['B']@x[t] + RS[s]['d']
        errs.append(np.linalg.norm(st-h[:,t]))
    errs = np.array(errs)
    hn = np.linalg.norm(h[:,64:])/np.sqrt(192)
    print(f"{s}: lin-vs-actual max err {errs.max():.3e}, reservoir rms {hn:.4f}, rel {errs.max()/hn:.2e}")

# joint reachable subspace from x-channels + bias channel
A_blk = np.block([[RS['A']['A'], np.zeros((48,48))],[np.zeros((48,48)), RS['B']['A']]])
B_blk = np.block([[RS['A']['B'], RS['A']['d'][:,None]],[RS['B']['B'], RS['B']['d'][:,None]]])
S = B_blk.copy(); K=None
for it in range(200):
    U,sv,_ = np.linalg.svd(S, full_matrices=False)
    k = int((sv > sv[0]*1e-12).sum()); U = U[:,:k]
    S2 = np.hstack([U, A_blk@U])
    U2,sv2,_ = np.linalg.svd(S2, full_matrices=False)
    k2 = int((sv2 > sv2[0]*1e-12).sum())
    if k2==k: K = U2[:,:k2]; break
    S = S2
m = K.shape[1]
A_v = K.T@A_blk@K; B_v = K.T@B_blk
CA_v = RS['A']['M']@K[:48]; CB_v = RS['B']['M']@K[48:]
print("joint minimal dim:", m, "invariance resid:", np.abs(A_blk@K - K@A_v@K.T... if False else np.abs(A_blk@K - K@(K.T@A_blk@K)).max())
np.savez('/work/joint.npz', K=K, A_v=A_v, B_v=B_v, CA_v=CA_v, CB_v=CB_v,
         coreA=RS['A']['core'], nonA=RS['A']['non'], coreB=RS['B']['core'], nonB=RS['B']['non'])
print("saved joint realization; CA_v shape", CA_v.shape, "CB_v", CB_v.shape)
