# WHY: Sweep the observability gate-weight w in the weighted balanced truncation, evaluate each
# variant with the exact analytic objective, build candidate networks for the best weights, and
# generate fresh test inputs (new seed) for an unbiased EXECUTE comparison.
import numpy as np
import scipy.linalg as sla

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}
j = np.load('/work/joint.npz')
A_v=j['A_v']; B_v=j['B_v']; CA_v=j['CA_v']; CB_v=j['CB_v']
coreA=j['coreA']; coreB=j['coreB']
m=16; k=12
Bx=B_v[:,:8].copy(); d_v=B_v[:,8].copy()

def p_same(kk): return sum(max(0,L-kk) for L in range(8,49))/(41*28)
Ea2=79024/(33*4096); var3=88200/(49*4096)/3
def Psp(kk): return {0:6/75,1:3/75,2:1/75}.get(kk,0.0)
def rlag(a_,b_,kk):
    if a_!=b_: return 0.25*Ea2*Psp(kk) if {a_,b_}=={6,7} else 0.0
    if a_<=2: return (1/3)*p_same(kk)
    if a_<=5: return var3 if kk==0 else 0.0
    return (0.75*Ea2 if a_==7 else Ea2)*Psp(kk)
Mgrid=1024; wgrid=2*np.pi*np.arange(Mgrid)/Mgrid
Sgrid=np.zeros((Mgrid,8,8))
for a_ in range(8):
    for b_ in range(8):
        Sgrid[:,a_,b_]=rlag(a_,b_,0)+2*sum(rlag(a_,b_,kk)*np.cos(kk*wgrid) for kk in range(1,49))
def state_cov(A,Bm):
    n=A.shape[0]; I=np.eye(n)
    L=np.linalg.solve(np.exp(1j*wgrid)[:,None,None]*I[None]-A[None],
                      np.broadcast_to(Bm,(Mgrid,n,Bm.shape[1])).copy())
    return np.einsum('mik,mkl,mjl->ij',L,Sgrid,L.conj()).real/Mgrid
def det_sim(A,d,T=256):
    xs=np.zeros((T,A.shape[0])); s=np.zeros(A.shape[0])
    for t in range(T): s=A@s+d; xs[t]=s
    return xs
P_full=state_cov(A_v,Bx); C_all=np.vstack([CA_v,CB_v])
vstar=np.linalg.solve(np.eye(m)-A_v,d_v); vd=det_sim(A_v,d_v)
groups={'A_g':(0,48),'B_g':(48,96),'A_o':(96,100),'B_o':(100,104)}

def make_BT(Cw):
    Q=sla.solve_discrete_lyapunov(A_v.T, Cw.T@Cw)
    X=sla.sqrtm(P_full).real; Y=sla.sqrtm(Q).real
    U1,sv,V1t=np.linalg.svd(Y@X)
    Tf=X@V1t.T@np.diag(sv**-0.5); Tb=np.diag(sv**0.5)@V1t@np.linalg.inv(X)
    A_b=Tb@A_v@Tf; Bfb=Tb@np.hstack([Bx,d_v[:,None]])
    return A_b[:k,:k], Bfb[:k,:8], Bfb[:k,8], Tf[:,:k], sv

def objective(A_r,B_r,d_r,T12):
    ur=np.linalg.solve(np.eye(k)-A_r,d_r); off=vstar-T12@ur
    ud=det_sim(A_r,d_r)
    A_e=sla.block_diag(A_v,A_r); B_e=np.vstack([Bx,B_r])
    P_e=state_cov(A_e,B_e)
    res={}
    for g,(a,b) in groups.items():
        Cg=C_all[a:b]
        Ed=((Cg@(vd.T-T12@ud.T-off[:,None]))**2).sum()
        Eg=np.hstack([Cg,-Cg@T12]); Es=256*np.trace(Eg@P_e@Eg.T)
        res[g]=np.sqrt(Ed+Es)
    # output-energy objective (E_j proxy): sum of output-channel error energies
    return res, np.sqrt(res['A_o']**2+res['B_o']**2)

def build(A_r,B_r,d_r,T12,fname):
    ur=np.linalg.solve(np.eye(k)-A_r,d_r); off=vstar-T12@ur
    P_r=state_cov(A_r,B_r); ud=det_sim(A_r,d_r)
    env=np.abs(ud).max(axis=0)+5*np.sqrt(np.diag(P_r))
    kappa=0.05/env.max()
    H=44
    W_ih=np.zeros((3*H,8)); b_ih=np.zeros(3*H)
    W_hh=np.zeros((3*H,H)); b_hh=np.zeros(3*H)
    V=np.zeros((8,H)); c=np.zeros(8)
    for i,u in enumerate(coreA):
        W_ih[i]=D['A_W_ih'][u]; b_ih[i]=D['A_b_ih'][u]
        W_ih[44+i]=D['A_W_ih'][64+u]; b_ih[44+i]=D['A_b_ih'][64+u]
        W_ih[88+i]=D['A_W_ih'][128+u]; b_ih[88+i]=D['A_b_ih'][128+u]
        W_hh[i,0:16]=D['A_W_hh'][u,coreA]; b_hh[i]=D['A_b_hh'][u]+CA_v[i]@off
        W_hh[44+i,0:16]=D['A_W_hh'][64+u,coreA]; b_hh[44+i]=D['A_b_hh'][64+u]+CA_v[16+i]@off
        W_hh[88+i,0:16]=D['A_W_hh'][128+u,coreA]; b_hh[88+i]=D['A_b_hh'][128+u]+CA_v[32+i]@off
        W_hh[i,32:44]=(CA_v[i]@T12)/kappa
        W_hh[44+i,32:44]=(CA_v[16+i]@T12)/kappa
        W_hh[88+i,32:44]=(CA_v[32+i]@T12)/kappa
    V[0:4,0:16]=D['A_V'][:,coreA]; c[0:4]=D['A_c']+CA_v[48:52]@off
    V[0:4,32:44]=(CA_v[48:52]@T12)/kappa
    for i,u in enumerate(coreB):
        mu=16+i
        W_ih[mu]=D['B_W_ih'][u]; b_ih[mu]=D['B_b_ih'][u]
        W_ih[44+mu]=D['B_W_ih'][64+u]; b_ih[44+mu]=D['B_b_ih'][64+u]
        W_ih[88+mu]=D['B_W_ih'][128+u]; b_ih[88+mu]=D['B_b_ih'][128+u]
        W_hh[mu,16:32]=D['B_W_hh'][u,coreB]; b_hh[mu]=D['B_b_hh'][u]+CB_v[i]@off
        W_hh[44+mu,16:32]=D['B_W_hh'][64+u,coreB]; b_hh[44+mu]=D['B_b_hh'][64+u]+CB_v[16+i]@off
        W_hh[88+mu,16:32]=D['B_W_hh'][128+u,coreB]; b_hh[88+mu]=D['B_b_hh'][128+u]+CB_v[32+i]@off
        W_hh[mu,32:44]=(CB_v[i]@T12)/kappa
        W_hh[44+mu,32:44]=(CB_v[16+i]@T12)/kappa
        W_hh[88+mu,32:44]=(CB_v[32+i]@T12)/kappa
    V[4:8,16:32]=D['B_V'][:,coreB]; c[4:8]=D['B_c']+CB_v[48:52]@off
    V[4:8,32:44]=(CB_v[48:52]@T12)/kappa
    for p in range(k):
        u=32+p
        b_hh[u]=30.0; b_ih[44+u]=-30.0
        W_ih[88+u]=kappa*B_r[p]; b_ih[88+u]=kappa*d_r[p]
        W_hh[88+u,32:44]=A_r[p]
    np.savez(fname, W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
    return kappa, max(np.abs(W_ih).max(), np.abs(W_hh).max(), np.abs(V).max(), np.abs(b_ih).max(), np.abs(b_hh).max(), np.abs(c).max())

for wgt in [0.0, 0.05, 0.1, 0.3, 0.7]:
    Cw=np.vstack([CA_v[48:],CB_v[48:],wgt*CA_v[:48],wgt*CB_v[:48]])
    A_r,B_r,d_r,T12,sv=make_BT(Cw)
    res,tot=objective(A_r,B_r,d_r,T12)
    print(f"w={wgt}: out-objective={tot:.5f} | " +
          " | ".join(f"{g}={v:.4f}" for g,v in res.items()))
    if wgt in (0.0, 0.05, 0.1):
        kap,mx=build(A_r,B_r,d_r,T12,f'/work/cand_w{int(wgt*100):02d}.npz')
        print(f"   built cand_w{int(wgt*100):02d}.npz kappa={kap:.5f} max|entry|={mx:.3g}")

# fresh test inputs (new seed)
rng=np.random.default_rng(12345)
def gen_seq(rng,T):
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
            u=rng.random(); v7=a if u<0.5 else (-a if u<0.75 else 0.)
            for s_ in range(t,min(t+L,T)): x[s_,6]=a; x[s_,7]=v7
            t+=L
        else: t+=1
    return x
X2=np.stack([gen_seq(rng,256) for _ in range(4)])
np.save('/work/inputs2.npy', X2)
print("saved fresh inputs", X2.shape)
