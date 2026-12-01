# WHY: Verify the corrected backbone model (per-unit zeta and rho constants from the weights)
# against measured states, quantify the linearization error in the 'u' signal (what the cores
# and readout see), and compute the analytic input covariance from the stated law.
import numpy as np
D = dict(np.load("/work/srcs.npz"))
d1 = np.load("/work/pass_1.npz")
X = np.load("/work/inputs.npy")
H=64
sig=lambda u: 0.5*(1+np.tanh(u/2))
for src in ["A","B"]:
    Wih,Whh,bih,bhh,V=D[f"{src}_W_ih"],D[f"{src}_W_hh"],D[f"{src}_b_ih"],D[f"{src}_b_hh"],D[f"{src}_V"]
    bb=np.where(np.linalg.norm(Wih[:H],axis=1)==0)[0]; core=np.setdiff1d(np.arange(H),bb)
    rho=sig(bih[:H][bb]+bhh[:H][bb]); zeta=sig(bih[H:2*H][bb]+bhh[H:2*H][bb])
    Win=Wih[2*H:][bb]; bin_=bih[2*H:][bb]; bhn=bhh[2*H:][bb]; G=Whh[2*H:][np.ix_(bb,bb)]
    hbb=d1[f"{src}__state"][:,:,bb]
    prev=np.concatenate([np.zeros((7,1,len(bb))),hbb[:,:-1,:]],axis=1)
    pre = np.einsum('nti,hi->nth',X,Win)+bin_+rho[None,None,:]*(np.einsum('nth,hj->ntj',prev,G)+bhn)
    pred=(1-zeta)[None,None,:]*np.tanh(pre)+zeta[None,None,:]*prev
    err=hbb-pred
    print(f"--- {src}: nonlinear-model residual: max {np.abs(err).max():.3e}, std {err.std():.3e} vs state std {hbb.std():.3e} -> rel {err.std()/hbb.std():.2e}")
    # linearized model simulation (causal, from h_0=0) vs measured
    M=np.diag(zeta)+np.diag((1-zeta)*rho)@G
    B=np.diag(1-zeta)@Win
    dcon=np.diag(1-zeta)@(bin_+rho*bhn)
    hlin=np.zeros_like(hbb)
    for t in range(256):
        x=X[:,t,:]
        hlin[:,t,:]=hlin[:,t-1,:]@M.T if t>0 else 0
        hlin[:,t,:]+=x@B.T+dcon
    C=np.vstack([Whh[:H][np.ix_(core,bb)],Whh[H:2*H][np.ix_(core,bb)],Whh[2*H:][np.ix_(core,bb)],V[:,bb]])
    zt=hbb.reshape(-1,len(bb)); zl=hlin.reshape(-1,len(bb))
    ut=zt@C.T; ul=zl@C.T
    print(f"  linear sim: state err rel {np.linalg.norm(zl-zt)/np.linalg.norm(zt):.3e}; u err rel {np.linalg.norm(ul-ut)/np.linalg.norm(ut):.3e}; |u| mean {np.linalg.norm(ut,axis=1).mean():.3f}")
    # contribution of backbone-u to outputs
    Vb=V[:,bb]; out_bb=zt@Vb.T
    print(f"  output contribution of backbone: mean norm {np.linalg.norm(out_bb,axis=1).mean():.3f} vs total output norm {np.linalg.norm(d1[f'{src}__outputs'].reshape(-1,4),axis=1).mean():.3f}")
    # steady state
    hss=np.linalg.solve(np.eye(len(bb))-M,dcon)
    print(f"  h_ss norm {np.linalg.norm(hss):.4f}; measured mean-state norm {np.linalg.norm(zt.mean(0)):.4f}")
    print(f"  eig(M): {np.round(np.sort(np.abs(np.linalg.eigvals(M)))[::-1][:6],4)}")
np.save("/work/inputs.npy", X)
# analytic input covariance from the law
var_c=np.zeros(8)
for ch in range(3): var_c[ch]=(64*65/3)/4096
K=np.arange(16,65); Ea2=np.mean(K**2)/4096
for ch in range(3,6): var_c[ch]=Ea2/3
Kp=np.arange(32,65); Ea2p=np.mean(Kp**2)/4096
cov=np.diag(var_c)
cov[6,6]=Ea2p*(1/13); cov[7,7]=(3/4)*Ea2p*(1/13); cov[6,7]=cov[7,6]=Ea2p/(4*13)
print("analytic input covariance diag:", np.round(np.diag(cov),5), " cov67:", round(cov[6,7],5))
np.save("/work/Sigmax.npy", cov)
