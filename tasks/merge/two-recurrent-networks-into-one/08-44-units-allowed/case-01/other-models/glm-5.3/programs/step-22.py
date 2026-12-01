# WHY: Compute the 16-dim shared reservoir's state covariance under the exact analytic PSD of the
# public input law, VALIDATE it against the empirical covariance of x_t reconstructed from the
# pass_1 EXECUTE states (x = K^T [h_resA; h_resB]), then perform weighted balanced truncation and
# compute per-group (A/B gates, A/B outputs) truncation error for k=10..14: stochastic part via the
# joint 32-dim covariance, deterministic transient part via exact simulation of the bias channel.
# All computations use weights, the public input law, and pass_1 activations as diagnostics only.
import numpy as np
import scipy.linalg as sla

j = np.load('/work/joint.npz')
K=j['K']; A_v=j['A_v']; B_v=j['B_v']; CA_v=j['CA_v']; CB_v=j['CB_v']
coreA=j['coreA']; nonA=j['nonA']; coreB=j['coreB']; nonB=j['nonB']
m = A_v.shape[0]
Bx = B_v[:,:8]; dvec = B_v[:,8]
C_all = np.vstack([CA_v, CB_v])   # 104 x 16 ; groups:
groups = {'A_gates':(0,48), 'B_gates':(48,96), 'A_out':(96,100), 'B_out':(100,104)}

# ---- analytic PSD of input law ----
def p_same(k):  # P(same control segment at lag k), segments L~U{8..48}
    return sum(max(0,L-k) for L in range(8,49))/(41*28)
Ea2 = 79024/(33*4096)
Psp = lambda k: {0:6/75,1:1/25,2:1/75}.get(k,0.0)
var3 = 88200/(49*4096)/3
def Smat(w):
    S=np.zeros((8,8))
    for c in range(3):
        S[c,c]=(1/3)*p_same(0)+2*sum((1/3)*p_same(k)*np.cos(k*w) for k in range(1,49))
    for c in range(3,6): S[c,c]=var3
    S[6,6]=Ea2*Psp(0)+2*Ea2*Psp(1)*np.cos(w)+2*Ea2*Psp(2)*np.cos(2*w)
    S[7,7]=0.75*Ea2*Psp(0)+2*0.75*Ea2*Psp(1)*np.cos(w)+2*0.75*Ea2*Psp(2)*np.cos(2*w)
    S[6,7]=S[7,6]=0.25*Ea2*Psp(0)+2*0.25*Ea2*Psp(1)*np.cos(w)+2*0.25*Ea2*Psp(2)*np.cos(2*w)
    return S
Mgrid=4096
wgrid=2*np.pi*np.arange(Mgrid)/Mgrid
Sgrid=np.array([Smat(w) for w in wgrid])

def state_cov(A, B, Sgrid, wgrid):
    n=A.shape[0]; P=np.zeros((n,n),dtype=complex); I=np.eye(n)
    for i in range(len(wgrid)):
        H=np.linalg.solve(np.exp(1j*wgrid[i])*I-A, B)
        P+=H@Sgrid[i]@H.conj().T
    return (P/len(wgrid)).real

P = state_cov(A_v, Bx, Sgrid, wgrid)
print("analytic state cov eigenvalues:", np.round(np.sort(np.linalg.eigvalsh(P))[::-1],8))

# ---- empirical x from pass_1 ----
dd=np.load('/work/pass_1.npz')
hAn=np.asarray(dd['A__state'])[:,:,nonA]  # [4,256,48]
hBn=np.asarray(dd['B__state'])[:,:,nonB]
hfull=np.concatenate([hAn.reshape(-1,48), hBn.reshape(-1,48)],axis=1)  # [1024,96]
Xemp=hfull@K  # = K^T h_full
print("empirical cov eigvs:", np.round(np.sort(np.linalg.eigvalsh(np.cov(Xemp.T)))[::-1],8))
print("emp mean |x|:", np.abs(Xemp.mean(0)).max(), " analytic fixed point |(I-A)^-1 d|:",
      np.abs(np.linalg.solve(np.eye(m)-A_v, dvec)).max())
# relative Frobenius comparison
Ce=np.cov(Xemp.T); sc=np.trace(Ce)/np.trace(P)
print("cov comparison: tr(Ce)=%.6e tr(P)=%.6e  ||Ce-P*tr-ratio||_F/||Ce||_F = %.4f" % (
    np.trace(Ce), np.trace(P), np.linalg.norm(Ce-P)/np.linalg.norm(Ce)))

# ---- deterministic trajectory (bias channel only, u=0) ----
T=256
def det_traj(A,d,T):
    xs=np.zeros((T,A.shape[0])); s=np.zeros(A.shape[0])
    for t in range(T):
        s=A@s+d; xs[t]=s
    return xs
det_full=det_traj(A_v,dvec,T)
# reader signal stats
for g,(a,b) in groups.items():
    Cg=C_all[a:b]
    sig_det=Cg@det_full.T          # [rows,T]
    sto=np.einsum('ij,jk,ik->i',Cg,P,Cg.T)  # row variances
    print(f"{g}: det RMS over t: {np.sqrt((sig_det.var(axis=1)).mean()):.5f}, sto RMS: {np.sqrt(sto.mean()):.5f}")
np.savez('/work/analysis1.npz', P=P, det_full=det_full)
print("saved.")
