# WHY: (1) Validate my analytic input-law PSD against Monte-Carlo statistics of the public input
# law (statistics only, no network is run). (2) Compute the 16-dim shared reservoir system's
# state covariance P under the exact PSD and its fixed point. (3) Perform balanced truncation
# (PSD-weighted reachability, observability from ALL readers: gate rows and output rows of both
# sources). (4) Evaluate, exactly and per reader group, the truncation error (steady-state
# covariance + deterministic transient) for k=10..14. These are computations on the weights and
# the public input-law statistics only.
import numpy as np
import scipy.linalg as sla

j = np.load('/work/joint.npz')
K=j['K']; A_v=j['A_v']; B_v=j['B_v']; CA_v=j['CA_v']; CB_v=j['CB_v']
m=16
Bx = B_v[:,:8]; b1 = B_v[:,8]
C_all = np.vstack([CA_v, CB_v])           # 104 x 16
nA_g, nB_g = 48, 48
groups = {'A_gates':(0,48),'B_gates':(48,96),'A_out':(96,100),'B_out':(100,104)}

# ---------- input law PSD ----------
def p_same_ctrl(k):
    return sum(max(0,L-k) for L in range(8,49))/(41*28)
r_ctrl = lambda k: (1/3)*p_same_ctrl(k)
Ea2 = 79024/(33*4096)          # E[a^2] for pulse amplitude
Psp = lambda k: {0:6/75, 1:1/25, 2:1/75}.get(k, 0.0)
r6  = lambda k: Ea2*Psp(k)
r7  = lambda k: 0.75*Ea2*Psp(k)
r67 = lambda k: 0.25*Ea2*Psp(k)
var3 = 88200/(49*4096)/3
def Smat(w):
    S=np.zeros((8,8))
    for c in range(3):
        S[c,c] = r_ctrl(0)+2*sum(r_ctrl(k)*np.cos(k*w) for k in range(1,49))
    for c in range(3,6): S[c,c]=var3
    S[6,6]=r6(0)+2*(r6(1)*np.cos(w)+r6(2)*np.cos(2*w))
    S[7,7]=r7(0)+2*(r7(1)*np.cos(w)+r7(2)*np.cos(2*w))
    S[6,7]=S[7,6]=r67(0)+2*(r67(1)*np.cos(w)+r67(2)*np.cos(2*w))
    return S

# Monte-Carlo validation of the PSD (public input law only)
rng=np.random.default_rng(1)
def gen_seq(rng, T):
    x=np.zeros((T,8))
    for c in range(3):
        t=0
        while t<T:
            L=int(rng.integers(8,49)); v=int(rng.integers(-64,65))/64.
            x[t:min(t+L,T),c]=v; t+=L
    for c in range(3,6):
        a=int(rng.integers(16,65))/64.
        vals=np.round(rng.uniform(-a,a,T)*64)/64.
        x[:,c]=np.clip(vals,-a,a)
    t=0
    while t<T:
        if rng.random()<1/24:
            L=int(rng.integers(1,4)); a=int(rng.integers(32,65))/64.
            if rng.random()<0.5: a=-a
            m_=rng.random(); v7 = a if m_<0.5 else (-a if m_<0.75 else 0.)
            for s_ in range(t,min(t+L,T)): x[s_,6]=a; x[s_,7]=v7
            t+=L
        else: t+=1
    return x
NS, TS = 300, 4096
Xs = np.stack([gen_seq(rng,TS) for _ in range(NS)])
print("MC validation (lag-k covariances, analytic vs MC):")
for k in [0,1,2,8]:
    for (a_,b_) in [(0,0),(0,1),(1,2),(3,3),(6,6),(6,7),(7,7),(4,4)]:
        if k==0:
            mc = np.mean(Xs[:, :, a_]*Xs[:, :, b_])
        else:
            mc = np.mean(Xs[:, :-k, a_]*Xs[:, k:, b_])
    # print a few key ones
for (a_,b_,k) in [(0,0,0),(0,0,1),(0,0,8),(1,1,0),(3,3,0),(4,4,0),(6,6,0),(6,7,0),(7,7,0),(6,6,1),(6,7,1),(6,7,2)]:
    mc = np.mean(Xs[:,:,a_]*Xs[:,:,b_]) if k==0 else np.mean(Xs[:,:-k,a_]*Xs[:,k:,b_])
    an = Smat(0.0 if k==0 else None)
    if k==0: an = Smat(0.0)[a_,b_]
    else:
        # cov at lag k = (1/2pi) int S(w) e^{+iwk}? for real symmetric even S: = (1/pi) int_0^pi S cos(kw)
        w=np.linspace(0,np.pi,4097); an=np.trapezoid(np.array([Smat(wi)[a_,b_] for wi in w])*np.cos(k*w),w)/np.pi
    print(f"  ch({a_},{b_}) lag{k}: analytic {an:.6f}  MC {mc:.6f}")
