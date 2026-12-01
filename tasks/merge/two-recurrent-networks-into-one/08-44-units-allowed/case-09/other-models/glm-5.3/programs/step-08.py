# WHY: Weight-space clustering to expose the lift construction: cluster backbone units by their
# G=W_hn column direction (units whose columns are parallel influence others identically up to
# scale => only a group combination of their states matters), check readout columns and the
# members' own pre-activation parameters within groups (looking for +/-epsilon split structure).
import numpy as np
D = dict(np.load("/work/srcs.npz"))
np.set_printoptions(linewidth=200, suppress=True, precision=6)

for src in ["A","B"]:
    Wih=D[f"{src}_W_ih"]; Whh=D[f"{src}_W_hh"]; bih=D[f"{src}_b_ih"]; bhh=D[f"{src}_b_hh"]; V=D[f"{src}_V"]
    H=64
    Win=Wih[2*H:]; Whn=Whh[2*H:]; bin_=bih[2*H:]; bhn=bhh[2*H:]
    nc = np.where(np.linalg.norm(Wih[:H],axis=1)==0)[0]
    core = np.setdiff1d(np.arange(H), nc)
    n=len(nc)
    G = Whn[np.ix_(nc,nc)]
    s = np.linalg.svd(G, compute_uv=False)
    print(f"===== {src}: {n} backbone units, {len(core)} core =====")
    print("G=Whn[nc,nc] singular values:"); print(np.round(s,6))
    print("rank(1e-9):", int((s>1e-9*s[0]).sum()), " rank(1e-6):", int((s>1e-6*s[0]).sum()), " rank(0.01):", int((s>0.01*s[0]).sum()))
    # cluster by column direction
    C = G / np.where(np.linalg.norm(G,axis=0)>0, np.linalg.norm(G,axis=0), 1)
    Cn = np.linalg.norm(G,axis=0)
    cos = np.abs(C.T@C)
    used=set(); groups=[]
    for i in range(n):
        if i in used: continue
        grp=[j for j in range(i,n) if j not in used and cos[i,j]>1-1e-7]
        used.update(grp); groups.append(grp)
    print("column-direction groups:", len(groups), "sizes:", sorted([len(g) for g in groups],reverse=True))
    Vn = V[:,nc]
    Winn=Win[nc]; binn=bin_[nc]; bhnn=bhn[nc]; Gr=G  # rows of G = members' own feedback rows
    for gi,grp in enumerate(groups):
        members=[nc[j] for j in grp]
        # V columns
        Vg = Vn[:,grp]
        equalV = np.round(Vg/np.where(np.abs(Vg[:,0:1])>1e-12,Vg[:,0:1],1),6)
        eqV = np.allclose(Vg, Vg[:,[0]]*np.sign(Vg[0,0])*np.sign(Vg[0,0]), atol=1e-9) if False else None
        # member own-params
        Ps = [np.concatenate([Winn[j], [binn[j]], Gr[j], [bhnn[j]]]) for j in grp]
        Pm = np.array(Ps)
        dev = (Pm - Pm[0]).max() if len(grp)>1 else 0.0
        scale = np.linalg.norm(Pm[0])
        print(f" group {gi}: units {members} Gcolnorms {np.round(Cn[grp],4)} Vcols {np.round(Vn[:,grp].ravel(),4)}")
        if len(grp)>1:
            print(f"   own-param rows: ||p0||={scale:.4f}, max|p_i - p_0|={dev:.6g}, relative={dev/scale:.3g}")
            # check sign pattern of G columns within group
            lead = G[:,grp[0]]
            print("   G col ratios:", [float(G[:,j]@lead/(lead@lead)) for j in grp])
            print("   V col ratios:", [float(Vn[:,j]@Vn[:,grp[0]]/(Vn[:,grp[0]]@Vn[:,grp[0]])+0.0) for j in grp])
