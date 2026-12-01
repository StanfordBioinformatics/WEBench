# WHY: Build all candidates before EXECUTE using only weights and input summary statistics.
import numpy as np, sys, json
from pathlib import Path
sys.path.insert(0,"/work")
from kernel import gaussian_pair_prob

A=W["W"]; b=W["b"]; M=W["M"]; L=W["L"]
z=np.load("/work/metrics_base.npz")
Cg=z["Cg"]; mg=z["mg"]; Sc=z["Sc"]; mc=z["mc"]
Sg=Cg+np.outer(mg,mg)
eg=np.clip(np.diag(Cg)/.07, .003, 1)
ec=np.clip(4*mc*(1-mc),0,1)
eco=.9*ec+.1*eg
coords=np.array([(i//8,i%8) for i in range(64)])
dist2=np.sum((coords[:,None]-coords[None,:])**2,axis=2)
R=np.exp(-dist2/(2*.65**2))
noise_local=np.sqrt(eg[:,None]*eg[None,:])*R
q=np.clip(((np.diag(Sc)+.0002)/(np.diag(Sg)+.0002))**.25,.25,2.)
moms={}
moms["identity"]=(np.zeros(64),np.eye(64))
moms["cal"]=(mc, .5*Sc+.5*np.outer(mc,mc)+.08*np.diag(eco))
moms["marginal"]=(mc, np.outer(mc,mc)+np.diag(.65*mc*(1-mc)+.01*eg))
moms["decoder"]=(mg, Sg+.02*np.diag(eg))
moms["blend"]=(.75*mg+.25*mc, .75*Sg+.25*Sc+.03*np.diag(eg))
moms["smooth"]=(.75*mg+.25*mc, .75*Sg+.25*Sc+.04*noise_local)
moms["support"]=(.75*q*mg+.25*mc, .75*(q[:,None]*Sg*q[None,:])+.25*Sc+.03*np.diag(.8*ec+.2*eg))
for k,(m,S) in moms.items():
    moms[k]=(m,(S+S.T)/2+1e-7*np.eye(64))

def symsqrt(A, inverse=False):
    e,Q=np.linalg.eigh((A+A.T)/2)
    e=np.maximum(e, max(e.max()*1e-12,1e-12))
    return (Q*(1/np.sqrt(e) if inverse else np.sqrt(e)))@Q.T

cache={}
def metric(moment, style, alpha=1.):
    m,S=moms[moment]
    B=M.T@M+alpha*(L.T@L)
    diag=np.diag(np.diag(B))
    if style=="identity": return np.eye(128)
    if style=="balanced": return B+diag
    if style=="diagonal": return diag
    if style=="dominant": return 4*B+diag
    if moment not in cache:
        C=S-np.outer(m,m)
        G=A@C@A.T
        sd=np.sqrt(np.maximum(np.diag(G),1e-12))
        t=(A@m+b)/sd
        corr=np.clip(G/np.outer(sd,sd),-1,1)
        Q=gaussian_pair_prob(t,corr)
        cache[moment]=Q
        print(moment, "analytic gate probability quantiles",
              np.round(np.quantile(np.diag(Q),[0,.1,.5,.9,1]),4))
    Q=cache[moment]; p=np.diag(Q)
    if style=="probdiag":
        H=np.diag(p*np.diag(B))
    elif style=="independent":
        H=p[:,None]*B*p[None,:]+np.diag(p*(1-p)*np.diag(B))
    elif style=="correlated":
        H=B*Q
    else: raise ValueError(style)
    return H+.1*np.diag(np.diag(H))+.02*diag

def factor(S,H,m=None):
    Sh=symsqrt(S); Si=symsqrt(S,True)
    Hh=symsqrt(H); Hi=symsqrt(H,True)
    T=Hh@A@Sh
    if m is None:
        P,s,Q=np.linalg.svd(T,full_matrices=False)
        U=Hi@(P[:,:32]*np.sqrt(s[:32]))
        V=(np.sqrt(s[:32])[:,None]*Q[:32])@Si
    else:
        u=Hh@A@m; u=u/np.linalg.norm(u)
        row=u@T; scale=np.sqrt(np.linalg.norm(row))
        E=T-np.outer(u,row)
        P,s,Q=np.linalg.svd(E,full_matrices=False)
        UU=np.column_stack([u*scale,P[:,:31]*np.sqrt(s[:31])])
        VV=np.row_stack([row/scale,np.sqrt(s[:31])[:,None]*Q[:31]])
        U=Hi@UU; V=VV@Si
    return U.astype(np.float64), V.astype(np.float64)

specs=[
("svd","identity","identity",1.,False),
("cal_input","cal","identity",1.,False),
("cal_head","cal","balanced",1.,False),
("marginal_head","marginal","balanced",1.,False),
("decoder_head","decoder","balanced",1.,False),
("blend_input","blend","identity",1.,False),
("blend_head","blend","balanced",1.,False),
("blend_diag","blend","diagonal",1.,False),
("blend_dominant","blend","dominant",1.,False),
("blend_probdiag","blend","probdiag",1.,False),
("blend_independent","blend","independent",1.,False),
("blend_correlated","blend","correlated",1.,False),
("smooth_correlated","smooth","correlated",1.,False),
("support_correlated","support","correlated",1.,False),
("decoder_correlated","decoder","correlated",1.,False),
("blend_logvar","blend","correlated",4.,False),
("blend_preserve_mean","blend","correlated",1.,True),
("support_preserve_mean","support","correlated",1.,True),
("marginal_correlated","marginal","correlated",1.,False),
("cal_correlated","cal","correlated",1.,False),
]
manifest=[]
for name,moment,style,alpha,exact in specs:
    m,S=moms[moment]; H=metric(moment,style,alpha)
    U,V=factor(S,H,m if exact else None)
    assert U.shape==(128,32) and V.shape==(32,64)
    assert np.isfinite(U).all() and np.isfinite(V).all()
    E=U@V-A
    rel=np.trace(H@E@S@E.T)/np.trace(H@A@S@A.T)
    filename=f"/work/{name}.npz"
    np.savez(filename,U=U,V=V)
    manifest.append(dict(name=name,path=filename,moment=moment,style=style,
                         alpha=alpha,preserve_mean=exact,matrix_relative_error=float(rel)))
    print(name,"relative weighted squared residual",round(rel,7),
          "max factor magnitude",round(max(abs(U).max(),abs(V).max()),3))
Path("/work/candidates.json").write_text(json.dumps(manifest,indent=2))
np.savez("/work/design_metrics.npz",**{k+"_S":v[1] for k,v in moms.items()})
# Establish a valid provisional answer without consulting any network behavior.
import shutil
shutil.copyfile("/work/blend_correlated.npz","/work/answer.npz")
print("Fixed 20-candidate comparison set; provisional answer is blend_correlated.")
