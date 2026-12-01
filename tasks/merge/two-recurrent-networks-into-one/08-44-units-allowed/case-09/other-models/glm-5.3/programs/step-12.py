# WHY: Analyze the measured EXECUTE results (states of A and B on law-generated inputs) together
# with the weights: backbone pre-activation magnitudes (via tanh inversion), PCA spectrum of the
# backbone states, reconstruction error of the readout signals vs. rank r, contribution of the
# backbone to gate/candidate/output arguments relative to total, and input-drive sizes.
import numpy as np
np.set_printoptions(linewidth=200, suppress=True, precision=6)
d = np.load("/work/pass_1.npz")
S = dict(np.load("/work/srcs.npz"))

for src in ["A","B"]:
    H = d[f"{src}__state"]; Y = d[f"{src}__outputs"]
    Wih=S[f"{src}_W_ih"]; Whh=S[f"{src}_W_hh"]; bih=S[f"{src}_b_ih"]; bhh=S[f"{src}_b_hh"]; V=S[f"{src}_V"]
    Win=Wih[128:]; Whn=Whh[128:]; bin_=bih[128:]; bhn=bhh[128:]
    core = np.where(np.linalg.norm(Wih[:64],axis=1)>0)[0]
    bb = np.setdiff1d(np.arange(64), core)
    print(f"================= {src} =================")
    print("Win[bb] row norms: min %.4g mean %.4g max %.4g" % (np.linalg.norm(Win[bb],axis=1).min(), np.linalg.norm(Win[bb],axis=1).mean(), np.linalg.norm(Win[bb],axis=1).max()))
    print("Win[core] row norms: mean %.4g max %.4g" % (np.linalg.norm(Win[core],axis=1).mean(), np.linalg.norm(Win[core],axis=1).max()))
    print("Win[bb] per-channel norms:", np.round(np.linalg.norm(Win[bb],axis=0),4))
    print("b_in[bb] abs max %.4g, b_hn[bb] abs max %.4g" % (np.abs(bin_[bb]).max(), np.abs(bhn[bb]).max()))
    # pre-activations of backbone units from measured states: tanh(a_t) = 2 h_t - h_{t-1}
    hbb = H[:,:,bb]  # [7,256,nbb]
    prev = np.concatenate([np.zeros((7,1,len(bb))), hbb[:,:-1,:]],axis=1)
    ta = 2*hbb - prev
    bad = (np.abs(ta)>=1.0).sum()
    a = np.arctanh(np.clip(ta,-0.999999,0.999999))
    print("backbone |tanh(a)| max: %.6f  (clipped count %d)" % (np.abs(ta).max(), bad))
    print("backbone |a| percentiles 50/90/99/99.9/max:", np.round(np.percentile(np.abs(a),[50,90,99,99.9]),6), np.abs(a).max())
    # PCA of backbone states
    X = hbb.reshape(-1,len(bb))
    mu = X.mean(0); Xc = X - mu
    C = Xc.T@Xc/len(X)
    ev, EV = np.linalg.eigh(C); ev=ev[::-1]; EV=EV[:,::-1]
    print("backbone state cov eigenvalues (all, desc):"); print(ev)
    print("cumulative fraction @r=1..14:", np.round(np.cumsum(ev)[:14]/ev.sum(),6))
    # reconstruction error of readout signals
    for r in [1,2,3,4,5,6,7,8,10,12,14]:
        P = EV[:,:r]
        rec = mu + (X-mu)@P@P.T
        err = X - rec
        def rel(Mfull, hfull, herr):
            sig = np.linalg.norm(hfull@Mfull.T); e = np.linalg.norm(herr@Mfull.T)
            return e/max(sig,1e-12)
        print(f" r={r}: rel.err Whn[core,bb]={rel(Whn[np.ix_(core,bb)],X,err):.2e} Whz[core,bb]={rel(Whh[64:128][np.ix_(core,bb)],X,err):.2e} Whr[core,bb]={rel(Whh[:64][np.ix_(core,bb)],X,err):.2e} V[bb]={rel(V[:,bb],X,err):.2e}")
    # contribution magnitudes (per-t, using measured states)
    Xc_full = d[f"{src}__state"].reshape(-1,64)
    coreH = Xc_full[:,core]; bbH = Xc_full[:,bb]
    Xin = np.load("/work/inputs.npy").reshape(-1,8)
    print("||Whn[core,bb] h_bb|| mean %.4f  ||Whn[core,core] h_core|| mean %.4f  ||Win[core] x|| mean %.4f" % (
        np.linalg.norm(bbH@Whn[np.ix_(core,bb)].T,axis=1).mean(),
        np.linalg.norm(coreH@Whn[np.ix_(core,core)].T,axis=1).mean(),
        np.linalg.norm(Xin@Win[core].T,axis=1).mean()))
    print("||Whz[core,bb] h_bb|| mean %.4f  ||Whz[core,core] h_core|| mean %.4f" % (
        np.linalg.norm(bbH@Whh[64:128][np.ix_(core,bb)].T,axis=1).mean(),
        np.linalg.norm(coreH@Whh[64:128][np.ix_(core,core)].T,axis=1).mean()))
    print("||V[:,bb] h_bb|| mean %.4f  ||V[:,core] h_core|| mean %.4f" % (
        np.linalg.norm(bbH@V[:,bb].T,axis=1).mean(), np.linalg.norm(coreH@V[:,core].T,axis=1).mean()))
    # DC structure: per-sequence time-mean of backbone state
    print("per-seq time-mean ||h_bb||:", np.round(np.linalg.norm(hbb.mean(axis=1),axis=1),5))
    print("fluctuation std per seq:", np.round([float(hbb[i].std()) for i in range(7)],6))
    print("zero-input probe h_bb mean (last 64 steps):", np.round(hbb[5,-64:].mean(axis=0),6))
    print("h_bb grand mean:", np.round(mu,6))
