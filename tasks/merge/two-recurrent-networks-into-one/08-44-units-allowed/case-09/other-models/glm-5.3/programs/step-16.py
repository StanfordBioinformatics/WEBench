# WHY: Verify the backbone gate constants from the weights (r = sig(b_ir+b_hr) since W rows are
# zero, z = sig(b_iz+b_hz)), then build the merged GRU with the correctly linearized backbone
# system M = 0.5I + 0.5*rho*G, reduced by empirical balanced truncation to 14 emulator units
# (which use r=z=0.5 exactly, so their own linearization is exact up to O(a^3) with a~1e-4).
import numpy as np
D = dict(np.load("/work/srcs.npz"))
d1 = np.load("/work/pass_1.npz")
H=64
sig=lambda u: 0.5*(1+np.tanh(u/2))
for src in ["A","B"]:
    Wih,Whh,bih,bhh=D[f"{src}_W_ih"],D[f"{src}_W_hh"],D[f"{src}_b_ih"],D[f"{src}_b_hh"]
    bb=np.where(np.linalg.norm(Wih[:H],axis=1)==0)[0]
    zc=sig(bih[H:2*H][bb]+bhh[H:2*H][bb]); rc=sig(bih[:H][bb]+bhh[:H][bb])
    print(src,"backbone z constants: unique min/max %.12f %.12f"%(zc.min(),zc.max()))
    print(src,"backbone r constants: min %.12f max %.12f mean %.12f"%(rc.min(),rc.max(),rc.mean()))
    # cross-check linearization against measured states: h_t - (0.5 tanh(.) + 0.5 h_{t-1}) with true rho
    rho=rc  # per-unit
    hbb=d1[f"{src}__state"][:,:,bb]
    prev=np.concatenate([np.zeros((1,len(bb))),hbb[:-1]],axis=0)
    X=np.load("/work/inputs.npy")
    G=Whh[2*H:][np.ix_(bb,bb)]
    a = (X[:,:,None,:]@Wih[2*H:][bb].T)[:,:,0,:] if False else None
    # compute pre-activation directly: n = W_in x + b_in + rho*(G h_prev + b_hn)
    Win=Wih[2*H:][bb]; bin_=bih[2*H:][bb]; bhn=bhh[2*H:][bb]
    pre = np.einsum('sti,hi->sth',X[:5],Win)+bin_+rho[None,None,:]*(np.einsum('sth,jh->stj' if False else 'sth,hj->stj',prev,G)+bhn)
    pred = 0.5*np.tanh(pre)+0.5*prev
    err = hbb-pred
    print(src,"linear-model residual per unit (max abs):",np.abs(err).max(), " rel:",np.abs(err).max()/np.abs(hbb).max())
    print(src,"|pre| max:",np.abs(pre).max())
