# WHY: Verify the per-unit-rho linearization h_t = 0.5*tanh(W_in x + b_in + rho*(G h + b_hn)) +
# 0.5 h_{t-1} against the measured backbone states, then compute the correct joint LTI
# (M = 0.5I + diag(rho)/2 * G) and check how the state distribution enters the core's n and
# z rows, and rebuild the merged GRU.
import numpy as np
D = dict(np.load("/work/srcs.npz"))
d1 = np.load("/work/pass_1.npz")
H=64
sig=lambda u: 0.5*(1+np.tanh(u/2))
X = np.load("/work/inputs.npy")
for src in ["A","B"]:
    Wih,Whh,bih,bhh=D[f"{src}_W_ih"],D[f"{src}_W_hh"],D[f"{src}_b_ih"],D[f"{src}_b_hh"]
    bb=np.where(np.linalg.norm(Wih[:H],axis=1)==0)[0]
    rho=sig(bih[:H][bb]+bhh[:H][bb])
    hbb=d1[f"{src}__state"][:,:,bb]   # [7,256,nbb]
    prev=np.concatenate([np.zeros((7,1,len(bb))),hbb[:,:-1,:]],axis=1)
    Win=Wih[2*H:][bb]; bin_=bih[2*H:][bb]; bhn=bhh[2*H:][bb]
    G=Whh[2*H:][np.ix_(bb,bb)]
    pre = np.einsum('nti,hi->nth',X,Win)+bin_+rho[None,None,:]*(np.einsum('nth,hj->ntj',prev,G)+bhn)
    pred = 0.5*np.tanh(pre)+0.5*prev
    err = hbb-pred
    print(src,"|pre| max: %.5f"%np.abs(pre).max()," residual max abs: %.3e"%np.abs(err).max(),
          " rel to state scale: %.3e"%(np.abs(err).max()/hbb.std()))
    print(src,"tanh-model check vs measured: state std %.5f, err/std %.3e"%(hbb.std(), np.abs(err).std()/hbb.std()))
    zeta=sig(bih[H:2*H][bb]+bhh[H:2*H][bb])
    print(src,"zeta constants: min %.6f max %.6f"%(zeta.min(),zeta.max()))
    # Now core rows: check core n-row uses full state, and core z row too; verify the source uses
    # h_{t-1} (full) for core gates. Also verify measured core gates are NOT saturated.
    core=np.where(np.linalg.norm(Wih[:H],axis=1)>0)[0]
    hcore=d1[f"{src}__state"][:,:,core]
    rz=Wih[:H][core]@X.transpose(0,2,1)+bih[:H][core][None,:,None] if False else None
    # compute r,z for core from states
    pr = np.einsum('nti,hi->nth',X,Wih[:H][core])+bih[:H][core]+np.einsum('nth,hj->nth',prev_full:=np.concatenate([np.zeros((7,1,64)),d1[f"{src}__state"][:,:-1,:]],axis=1)[:,:,core],Whh[:H][np.ix_(core,core)])+np.einsum('nth,hj->nth',prev[:,:,bb],Whh[:H][np.ix_(core,bb)])
    r_core=sig(pr)
    print(src,"core r range: %.4f..%.4f  mean %.4f"%(r_core.min(),r_core.max(),r_core.mean()))
    pz = np.einsum('nti,hi->nth',X,Wih[H:2*H][core])+bih[H:2*H][core]+np.einsum('nth,hj->nth',prev_full[:,:,core],Whh[H:2*H][np.ix_(core,core)])+np.einsum('nth,hj->nth',prev[:,:,bb],Whh[H:2*H][np.ix_(core,bb)])
    z_core=sig(pz)
    print(src,"core z range: %.4f..%.4f  mean %.4f"%(z_core.min(),z_core.max(),z_core.mean()))
    np.savez(f"/work/{src}_bbmodel.npz", rho=rho, zeta=zeta, G=G, Win=Win, bin_=bin_, bhn=bhn, bb=bb, core=core)
