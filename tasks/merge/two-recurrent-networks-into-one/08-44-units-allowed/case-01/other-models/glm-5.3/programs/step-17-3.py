# WHY: Validate the reservoir linearization against pass_1 actual states (free diagnostic), then
# set up the correct error analysis machinery with consistent definitions:
#   - fixed point h* = (I-A)^{-1} d, absorbed into readout biases
#   - error-relevant signal is delta_h_t = h_t - h*, driven by B u_t (u zero-mean-ish)
#   - whitened reachability Gramian P = sum_{k>=0} A^k B Lambda B^T (A^T)^k
#   - truncation error for group g: tr(C_g P_err C_g^T) where P_err = Gramian of the error system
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
    print(s, "core:", core.tolist()[:6], "...", "reservoir n=48")

dd = np.load('/work/pass_1.npz')
X = np.load('/work/inputs.npy')
for s in ['A','B']:
    non = RS[s]['non']
    h = dd[f'{s}__state'][0,:,non].T  # 48 x 256
    x = X[0]
    st = np.zeros(48); errs = []
    for t in range(256):
        st = RS[s]['A']@st + RS[s]['B']@x[t] + RS[s]['d']
        errs.append(np.linalg.norm(st-h[:,t]))
    errs = np.array(errs)
    hn = np.linalg.norm(h[:,64:])/np.sqrt(192)
    print(f"{s}: lin-vs-actual max err {errs.max():.3e}, state rms {hn:.4f}, rel {errs.max()/hn:.2e}")
