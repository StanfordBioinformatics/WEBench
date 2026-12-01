# WHY: The previous error numbers (1e6) are clearly a bug. I diagnose step by step:
# (1) validate the joint linearization against the actual reservoir states from pass_1 (free
# diagnostic), (2) validate the covariance machinery by simulating the input law directly and
# comparing to the analytic steady-state covariance, (3) recompute balanced Hankel values with a
# standard, well-tested algorithm, and (4) check that the stacked system's B matrix (reachability)
# from x alone (8 columns) has the right rank/decay and its error for k=16.
import numpy as np
import scipy.linalg as sla

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}
def sigm(u): return 1/(1+np.exp(-u))

# ---------- joint linearization ----------
RS = {}
for s in ['A','B']:
    Wih=D[f'{s}_W_ih']; Whh=D[f'{s}_W_hh']; bih=D[f'{s}_b_ih']; bhh=D[f'{s}_b_hh']
    core = np.where(np.linalg.norm(Whh[:64],axis=1)>0)[0]
    non = np.setdiff1d(np.arange(64), core)
    Z = sigm(bih[64:128][non]+bhh[64:128][multi_k]=None
