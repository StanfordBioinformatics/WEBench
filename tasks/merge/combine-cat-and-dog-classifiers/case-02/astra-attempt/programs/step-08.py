# WHY: Improve the fixed weight-only objective using downstream path norms and constrained filter-prototype optimization.
import numpy as np, shutil
p="/work/shared_merge.py"
code=open(p).read()
shutil.copy("/work/answer.npz","/work/shared_v3.npz")
code=code.replace('from scipy.linalg import eigh, solve','from scipy.linalg import eigh, solve\nfrom scipy.optimize import minimize')
start=code.index('    wp=np.einsum',code.index('def merge_rows'))
end=code.index('    ko=kernel(d);',start)
new=r'''    # Optimize a Nyström reconstruction objective of a polynomial weight kernel.
    # Variables are nonnegative combinations of source filters, not sample responses.
    x=d/n[:,None]
    z0=m*n[None,:]
    z0/=z0.sum(1,keepdims=True)
    pp=z0@x
    pp/=np.linalg.norm(pp,axis=1,keepdims=True)
    sim=pp@x.T
    allowed=np.zeros_like(z0,dtype=bool)
    for j in range(k):
        allowed[j,np.argsort(sim[j])[-min(10,len(d)):]]=True
    allowed|=(z0>0)
    q=p**2
    q/=q.sum()
    penalty=.001
    def objective(flat):
        zc=flat.reshape(k,len(d))
        pp0=zc@x
        pn=np.maximum(np.linalg.norm(pp0,axis=1),1e-12)
        pp=pp0/pn[:,None]
        cp=x@pp.T
        cc=pp@pp.T
        kop=.125*(1+cp)**2+.25
        kpp=.125*(1+cc)**2+.25+.004*np.eye(k)
        aa=solve(kpp,kop.T,assume_a="pos").T
        loss=.75-np.sum(q[:,None]*kop*aa)
        gradp=(-.5*(q[:,None]*aa)*(1+cp)).T@x
        gradp+=.5*((aa.T@(q[:,None]*aa))*(1+cc))@pp
        gradp=(gradp-pp*np.sum(gradp*pp,axis=1,keepdims=True))/pn[:,None]
        grad=gradp@x.T
        loss+=penalty*np.sum((zc-z0)**2)
        grad+=2*penalty*(zc-z0)
        return float(loss),grad.ravel()
    bounds=[(0.,None) if a else (0.,0.) for a in allowed.ravel()]
    before=objective(z0.ravel())[0]
    opt=minimize(objective,z0.ravel(),jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":180,"ftol":1e-12,"gtol":1e-8,"maxls":30})
    zz=opt.x.reshape(k,len(d))
    zz/=np.maximum(np.linalg.norm(zz@x,axis=1,keepdims=True),1e-12)
    m=zz/n[None,:]
    wp=np.einsum('ji,i...->j...',m,w)
    bp=m@b
    dp=m@d
    single=[]  # Prototypes are now optimized rather than exact singleton copies.
    print(name,"weight-kernel objective",round(before,7),"->",round(float(opt.fun),7),
          "iterations",opt.nit)
'''
code=code[:start]+new+code[end:]
where='    w=np.concatenate([v[s]["c1_W"] for s in "AB"])'
replacement=r'''    path={}
    for s in "AB":
        h=v[s]["head_W"]-v[s]["head_W"].mean(0,keepdims=True)
        pf=np.sum(h*h,axis=0)
        pr=.5*((pf[:,None]*v[s]["fc_W"]**2).sum(0)+np.sum((h@v[s]["fc_W"])**2,axis=0))
        avs=v[s]["att_v"]**2
        pr+=.1*pr.mean()*avs/max(avs.mean(),1e-15)
        ph=pr+np.einsum('o,oihw->i',pr,v[s]["c5_W"]**2,optimize=True)
        p3=ph*np.sum(v[s]["c4_W"]**2,axis=(1,2,3))
        p2=np.einsum('o,oihw->i',p3,v[s]["c3_W"]**2,optimize=True)
        p1=np.einsum('o,oihw->i',p2,v[s]["c2_W"]**2,optimize=True)
        path[s]=(p1,p2)
    w=np.concatenate([v[s]["c1_W"] for s in "AB"])'''
code=code.replace(where,replacement)
code=code.replace('np.concatenate([np.sqrt(np.sum(v[s]["c2_W"]**2,axis=(0,2,3))) for s in "AB"])',
                  'np.concatenate([np.sqrt(path[s][0]) for s in "AB"])')
code=code.replace('np.concatenate([np.sqrt(np.sum(v[s]["c3_W"]**2,axis=(0,2,3))) for s in "AB"])',
                  'np.concatenate([np.sqrt(path[s][1]) for s in "AB"])')
code=code.replace('    imp_r=np.sum(fw**2,axis=0)',
'''    pfc=np.sum(hw**2,axis=0)
    imp_r=.5*((pfc[:,None]*fw**2).sum(0)+np.sum((hw@fw)**2,axis=0))
    for a in [slice(0,128),slice(128,256)]:
        aa=av[a]**2
        imp_r[a]+=.1*imp_r[a].mean()*aa/max(aa.mean(),1e-15)''')
open(p,"w").write(code)
import sys
sys.path.insert(0,"/work")
exec(compile(code,p,"exec"))
ans,maps=build(np.load("/work/sources.npz"))
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
np.savez("/work/shared_maps.npz",**maps)
print("Saved final construction:",sum(v.size for v in ans.values()),"finite parameters:",
      all(np.isfinite(v).all() for v in ans.values()))
