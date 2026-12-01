# WHY: Evaluate PSD-weighted balanced truncation of the shared 16-dim reservoir system for k=8..14,
# computing per reader group (A gates, B gates, A outputs, B outputs) the exact truncation error
# (deterministic transient + steady-state stochastic covariance) relative to the group's own
# signal. The einsum is fixed with explicit matrix products.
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
sig = {}
for g,(a,b) in groups.items():
    Cg=C_all[a:b]
    sdf=(Cg@det_full.T); sdf=sdf-sdf.mean(axis=1,keepdims=True)
    sto=np.sqrt(np.diag(Cg@P_full@Cg.T).mean())
    sig[g]=(np.sqrt((sdf**2).mean()), sto)
    print(f"{g}: det rms {sig[g][0]:.5f}, sto rms {sig[g][1]:.5f}")

dd=np.load('/work/pass_1.npz')
for s in ['A','B']:
    y=np.asarray(dd[f'{s}__outputs']).reshape(-1,4)
    print(s,"output per-channel std:", np.round(y.std(0),4), " rms around mean:", np.round(np.sqrt(((y-y.mean(0))**2).mean()),4))

Q = sla.solve_discrete_lyapunov(A_v.T, C_all.T@C_all)
X = sla.sqrtm(P_full).real
Y = sla.sqrtm(Q).real
U1,sv,V1t = np.linalg.svd(Y@X)
print("\nPSD-weighted balanced HVs:", np.array2string(sv, precision=5))
Tf = X@V1t.T@np.diag(sv**-0.5)
Tb = np.diag(sv**0.5)@U1.T@np.linalg.inv(X)
print("transform check:", np.abs(Tb@Tf-np.eye(m)).max())
A_b = Tb@A_v@Tf; Bfull_b = Tb@np.hstack([Bx,dvec[:,None]]); C_b = C_all@Tf

for k in [8,10,11,12,13,14]:
    A_r = A_b[:k,:k]; B_r = Bfull_b[:k,:]
    A_e = sla.block_diag(A_b, A_r)
    B_e = np.vstack([Bfull_b, B_r])[:, :8]
    d_e = np.vstack([Bfull_b, B_r])[:,8]
    P_e = state_cov(A_e, B_e)
    det_e = det_traj(A_e, d_e)
    parts=[]
    for g,(a,b) in groups.items():
        Cg=C_b[a:b]
        C_e = np.hstack([Cg, -Cg[:,:k]])
        sdf=C_e@det_e.T; sdf=sdf-sdf.mean(axis=1,keepdims=True)
        sto=np.sqrt(np.diag(C_e@P_e@C_e.T).mean())
        err=np.sqrt((sdf**2).mean()+sto**2)
        s_tot=np.sqrt(sig[g][0]**2+sig[g][1]**2)
        parts.append(f"{g} err={err:.6f} rel={err/s_tot:.5f}")
    print(f"k={k}: " + " | ".join(parts))

np.savez('/work/analysis2.npz', P_full=P_full, sv=sv, Tf=Tf, Tb=Tb, A_b=A_b, Bfull_b=Bfull_b, C_b=C_b)
print("saved analysis2")
