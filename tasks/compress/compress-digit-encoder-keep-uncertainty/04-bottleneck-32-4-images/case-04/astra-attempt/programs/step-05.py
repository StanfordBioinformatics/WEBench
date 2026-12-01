# WHY: Finish the predefined weight-only candidates after a NumPy compatibility error.
import numpy as np, sys, json, shutil
from pathlib import Path
sys.path.insert(0,"/work")
from kernel import gaussian_pair_prob
A=W["W"]; M=W["M"]; L=W["L"]; b=W["b"]
z=np.load("/work/metrics_base.npz")
Cg,mg,Sc,mc=[z[k] for k in ("Cg","mg","Sc","mc")]
Sg=Cg+np.outer(mg,mg)
eg=np.clip(np.diag(Cg)/.07,.003,1)
ec=np.clip(4*mc*(1-mc),0,1)
q=np.clip(((np.diag(Sc)+.0002)/(np.diag(Sg)+.0002))**.25,.25,2)
coords=np.array([(i//8,i%8) for i in range(64)])
R=np.exp(-np.sum((coords[:,None]-coords[None,:])**2,axis=2)/(2*.65**2))
moms={
"identity":(np.zeros(64),np.eye(64)),
"cal":(mc,.5*Sc+.5*np.outer(mc,mc)+.08*np.diag(.9*ec+.1*eg)),
"marginal":(mc,np.outer(mc,mc)+np.diag(.65*mc*(1-mc)+.01*eg)),
"decoder":(mg,Sg+.02*np.diag(eg)),
"blend":(.75*mg+.25*mc,.75*Sg+.25*Sc+.03*np.diag(eg)),
"smooth":(.75*mg+.25*mc,.75*Sg+.25*Sc+.04*np.sqrt(eg[:,None]*eg[None,:])*R),
"support":(.75*q*mg+.25*mc,.75*q[:,None]*Sg*q[None,:]+.25*Sc+.03*np.diag(.8*ec+.2*eg))
}
for k,(m,S) in moms.items(): moms[k]=(m,(S+S.T)/2+1e-7*np.eye(64))

def root(B,inv=False):
    e,P=np.linalg.eigh((B+B.T)/2)
    e=np.maximum(e,max(1e-12,e.max()*1e-12))
    return (P*(e**(-.5 if inv else .5)))@P.T
cache={}
def metric(moment,style,alpha):
    B=M.T@M+alpha*L.T@L; dg=np.diag(np.diag(B))
    if style=="identity": return np.eye(128)
    if style=="balanced": return B+dg
    if style=="diagonal": return dg
    if style=="dominant": return 4*B+dg
    if moment not in cache:
        m,S=moms[moment]; G=A@(S-np.outer(m,m))@A.T
        sd=np.sqrt(np.maximum(np.diag(G),1e-12))
        cache[moment]=gaussian_pair_prob((A@m+b)/sd,G/np.outer(sd,sd))
    Q=cache[moment]; p=np.diag(Q)
    if style=="probdiag": H=np.diag(p*np.diag(B))
    elif style=="independent": H=p[:,None]*B*p[None,:]+np.diag(p*(1-p)*np.diag(B))
    elif style=="correlated": H=B*Q
    else: raise ValueError(style)
    return H+.1*np.diag(np.diag(H))+.02*dg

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
("cal_correlated","cal","correlated",1.,False)]
manifest=[]
for name,moment,style,alpha,exact in specs:
    m,S=moms[moment]; H=metric(moment,style,alpha)
    Sh,Si,Hh,Hi=root(S),root(S,True),root(H),root(H,True)
    T=Hh@A@Sh
    if not exact:
        P,s,Q=np.linalg.svd(T,full_matrices=False)
        U=Hi@(P[:,:32]*np.sqrt(s[:32]))
        V=(np.sqrt(s[:32])[:,None]*Q[:32])@Si
    else:
        u=Hh@A@m; u/=np.linalg.norm(u)
        row=u@T; scale=np.sqrt(np.linalg.norm(row))
        P,s,Q=np.linalg.svd(T-np.outer(u,row),full_matrices=False)
        U=Hi@np.column_stack([u*scale,P[:,:31]*np.sqrt(s[:31])])
        V=np.vstack([row/scale,np.sqrt(s[:31])[:,None]*Q[:31]])@Si
        print(name,"mean-direction preservation error",np.linalg.norm((U@V-A)@m))
    U=U.astype(np.float64); V=V.astype(np.float64)
    assert np.isfinite(U).all() and np.isfinite(V).all()
    E=U@V-A
    rel=np.trace(H@E@S@E.T)/np.trace(H@A@S@A.T)
    path=f"/work/{name}.npz"
    np.savez(path,U=U,V=V)
    manifest.append(dict(name=name,path=path,moment=moment,style=style,alpha=alpha,
                         preserve_mean=exact,matrix_relative_error=float(rel)))
Path("/work/candidates.json").write_text(json.dumps(manifest,indent=2))
np.savez("/work/design_metrics.npz",**{k+"_S":v[1] for k,v in moms.items()},
         **{k+"_m":v[0] for k,v in moms.items()})
shutil.copyfile("/work/blend_correlated.npz","/work/answer.npz")
print("Completed",len(manifest),"fixed candidates. No EXECUTE observations have been used.")
