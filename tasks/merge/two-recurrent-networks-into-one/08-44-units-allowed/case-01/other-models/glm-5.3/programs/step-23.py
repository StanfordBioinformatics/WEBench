# WHY: Evaluate PSD-weighted balanced truncation of the shared 16-dim reservoir system.
# For k=10..14, compute per reader group (A gates, B gates, A outputs, B outputs) the exact
# truncation error: deterministic transient (exact 256-step simulation of both systems from 0)
# plus steady-state stochastic covariance via the analytic input-law PSD. Compare with the
# group's own signal magnitude and with the source output variance (from pass_1) to predict E_j.
import numpy as np
import scipy.linalg as sla

j = np.load('/work/joint.npz')
K=j['K']; A_v=j['A_v']; B_v=j['B_v']; CA_v=j['CA_v']; CB_v=j['CB_v']
m=16
Bx = B_v[:,:8].copy(); dvec = B_v[:,8].copy()
C_all = np.vstack([CA_v, CB_v])
groups = {'A_gates':(0,48),'B_gates':(48,96),'A_out':(96,100),'B_out':(100,104)}

def p_same(k): return sum(max(0,L-k) for L in range(8,49))/(41*28)
Ea2 = 79024/(33*4096); Psp=lambda k:{0:6/75,1:1/25,2:1/75}.get(k,0.0); var3=88200/(49*4096)/3
def Smat(w):
    S=np.zeros((8,8))
    for c in range(3):
        S[c,c]=(1/3)*p_same(0)+2*sum((1/3)*p_same(k)*np.cos(k*w) for k in range(1,49))
    for c in range(3,6): S[c,c]=var3
    S[6,6]=Ea2*(Psp(0)+2*Psp(1)*np.cos(w)+2*Psp(2)*np.cos(2*w))
    S[7,7]=0.75*Ea2*(Psp(0)+2*Psp(1)*np.cos(w)+2*Psp(2)*np.cos(2*w))
    S[6,7]=S[7,6]=0.25*Ea2*(Psp(0)+2*Psp(1)*np.cos(w)+2*Psp(2)*np.cos(2*w))
    return S
Mgrid=4096
wgrid=2*np.pi*np.arange(Mgrid)/Mgrid
Sgrid=np.array([Smat(w) for w in wgrid])

def state_cov(A,Bm):
    n=A.shape[0]; P=np.zeros((n,n),dtype=complex); I=np.eye(n)
    for i in range(len(wgrid)):
        H=np.linalg.solve(np.exp(1j*wgrid[i])*I-A,Bm)
        P+=H@Sgrid[i]@H.conj().T
    return (P/len(wgrid)).real

def det_traj(A,d,T=256):
    xs=np.zeros((T,A.shape[0])); s=np.zeros(A.shape[0])
    for t in range(T):
        s=A@s+d; xs[t]=s
    return xs

P_full = state_cov(A_v,Bx)
det_full = det_traj(A_v,dvec)
# signal per group (what the reservoir readouts actually contribute)
sig = {}
for g,(a,b) in groups.items():
    Cg=C_all[a:b]
    sdf=Cg@det_full.T                     # [rows,T]
    sdf = sdf - sdf.mean(axis=1,keepdims=True)
    sto=np.einsum('ij,jk,ki->i',Cg,P_full,Cg)
    sig[g]=(np.sqrt((sdf**2).mean()), np.sqrt(sto.mean()))
    print(f"{g}: det-part rms {sig[g][0]:.5f}, sto-part rms {sig[g][1]:.5f}")

# source output variance from pass_1 (denominator scale for E_j)
dd=np.load('/work/pass_1.npz')
for s in ['A','B']:
    y=np.asarray(dd[f'{s}__outputs']).reshape(-1,4)
    print(s,"output per-channel std:", np.round(y.std(0),4), " overall rms around mean:", np.round(np.sqrt(((y-y.mean(0))**2).mean()),4))

# PSD-weighted balanced truncation
Q = sla.solve_discrete_lyapunov(A_v.T, C_all.T@C_all)
# balanced transform for (P_full, Q)
X = sla.sqrtm(P_full).real
Y = sla.sqrtm(Q).real
U1,sv,V1t = np.linalg.svd(Y@X)
print("\nPSD-weighted balanced HVs:", np.array2string(sv, precision=5))
T = np.linalg.inv(X)@ (U1) @ np.diag(sv**-0.5)   # x_bal = T x  (need care)
# do it cleanly: P = X X^T, Q = Y Y^T, Y X = U1 diag(sv) V1t
# balancing: S = X, R = Y. Use: T_bal = X^{-1}? Use standard: L = Y X ; T = X V1t^T? 
# Let's use: x = X @ V1t.T @ diag(sv^{-1/2}) @ xb  => xb = diag(sv^{1/2}) @ U1.T @ X^{-1} @ x
Tf = X@V1t.T@np.diag(sv**-0.5)      # x = Tf xb
Tb = np.diag(sv**0.5)@U1.T@np.linalg.inv(X)  # xb = Tb x
A_b = Tb@A_v@Tf; B_b = Tb@np.hstack([Bx,dvec[:,None]]); C_b = C_all@Tf
chk = np.abs(Tb@Tf - np.eye(m)).max()
print("transform check (should be ~0):", chk)
print("balanced A eig |.|:", np.round(np.sort(np.abs(np.linalg.eigvals(A_b)))[::-1],4))

for k in [8,10,11,12,13,14]:
    A_r = A_b[:k,:k]; B_r = B_b[:k,:]; 
    # error system
    A_e = sla.block_diag(A_b, A_r)
    B_e = np.vstack([B_b, B_r])[:, :8]
    d_e = np.vstack([B_b, B_r])[:,8]
    P_e = state_cov(A_e, B_e)
    det_e = det_traj(A_e, d_e)
    line=[f"k={k}:"]
    for g,(a,b) in groups.items():
        Cg=C_b[a:b]
        C_e = np.hstack([Cg, -Cg[:,:k]])
        sdf=C_e@det_e.T; sdf=sdf-sdf.mean(axis=1,keepdims=True)
        sto=np.einsum('ij,jk,ki->i',C_e,P_e,C_e)
        err=np.sqrt((sdf**2).mean()+sto.mean())
        s_tot=np.sqrt(sig[g][0]**2+sig[g][1]**2)
        line.append(f"{g} err={err:.5f} (rel {err/s_tot:.4f})")
    print(" | ".join(line))
