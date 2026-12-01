# WHY: Rebuild the joint reservoir realization and the error analysis with consistent, correct
# definitions. The deterministic (bias-channel) component is treated as a FIXED OFFSET that is
# absorbed into the readout bias; only deviations from it are error-relevant. I validate the
# linearization against the pass_1 states, then compute whitened reach/observability Gramians and
# the truncation error of the k=16 balanced reduction, per group (A/B gates and outputs), all
# from weights plus the public input-law spectrum.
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

# validate linearization vs pass_1 (h0=0, exact recurrence)
dd = np.load('/work/pass_1.npz')
for s in ['A','B']:
    non = RS[s]['non']
    h = dd[f'{s}__state'][0,:,non].T  # 48 x 256
    x = dd_inputs = np.load('/work/inputs.npy')[0]  # 256 x 8
    hp = np.linalg.solve(np.eye(48)-RS[s]['A'], RS[s]['d'])
    err = []
    st = np.zeros(48)
    for t in range(256):
        st = RS[s]['A']@st + RS[s]['B']@x[t] + RS[s]['d']
        err.append(np.linalg.norm(st-h[:,t]))
    err = np.array(err)
    print(s, "lin vs actual: max err %.3e  (state norm ~%.3f)" % (err.max(), np.linalg.norm(h)/np.sqrt(256)))
