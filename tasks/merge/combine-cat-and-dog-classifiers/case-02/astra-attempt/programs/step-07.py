# WHY: Construct a fully shared candidate by minimizing weight-derived dictionary reconstruction objectives.
import numpy as np, shutil
shutil.copy("/work/answer.npz","/work/branched_v2.npz")
code=r'''
import numpy as np
from scipy.linalg import eigh, solve
from merge_weights import psqrt, spatial, desc, kernel, kernel_gram, cluster

def cross_kernel(x,y):
    nx=np.maximum(np.linalg.norm(x,axis=1),1e-12)
    ny=np.maximum(np.linalg.norm(y,axis=1),1e-12)
    c=np.clip((x@y.T)/np.outer(nx,ny),-1,1)
    return .5*np.outer(nx,ny)*((1+c)/2)**2

def project(koo,kop,kpp,mo=None,mp=None,ridge=.008,exact=None):
    no=np.sqrt(np.maximum(np.diag(koo),1e-15))
    np_=np.sqrt(np.maximum(np.diag(kpp),1e-15))
    a=kpp/np.outer(np_,np_)
    b=kop/np.outer(no,np_)
    a=a+ridge*np.eye(len(kpp))
    if mo is not None:
        m=mp/np_
        a+=2.*np.outer(m,m)
        b+=2.*np.outer(mo/no,m)
    un=solve(a,b.T,assume_a="pos").T
    u=un*no[:,None]/np_[None,:]
    if exact is not None:u[exact]=np.eye(len(exact))
    err=np.diag(koo)-2*np.sum(u*kop,axis=1)+np.sum((u@kpp)*u,axis=1)
    return u,np.maximum(err,0)

def refine_groups(d,importance,k):
    groups,n,p=cluster(d,importance,k)
    x=d/n[:,None]
    prev=None
    for _ in range(50):
        c=np.array([(x[g]*p[g,None]).sum(0) for g in groups])
        c/=np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1e-12)
        sim=x@c.T
        assign=sim.argmax(1)
        counts=np.bincount(assign,minlength=k)
        for j in np.flatnonzero(counts==0):
            loss=p*(1-sim[np.arange(len(d)),assign])
            loss[counts[assign]<=1]=-np.inf
            i=int(np.argmax(loss))
            counts[assign[i]]-=1;assign[i]=j;counts[j]+=1
        if prev is not None and np.array_equal(assign,prev):break
        prev=assign.copy()
        groups=[np.flatnonzero(assign==j).tolist() for j in range(k)]
    return groups,n,p

def merge_rows(w,b,d,importance,k,name):
    groups,n,p=refine_groups(d,importance,k)
    m=np.zeros((k,len(d)))
    single=[]
    for j,g in enumerate(groups):
        wt=p[g]/p[g].sum()
        center=(wt[:,None]*d[g]/n[g,None]).sum(0)
        mag=max(np.linalg.norm(center),1e-12)
        m[j,g]=wt/n[g]/mag
        if len(g)==1:single.append((g[0],j))
    wp=np.einsum('ji,i...->j...',m,w)
    bp=m@b
    dp=m@d
    ko=kernel(d);kp=kernel(dp);kop=cross_kernel(d,dp)
    # The polynomial kernel has a known constant component.
    mo=np.linalg.norm(d,axis=1)/np.sqrt(8.)
    mp=np.linalg.norm(dp,axis=1)/np.sqrt(8.)
    u,er=project(ko,kop,kp,mo,mp)
    for i,j in single:
        u[i]=0.;u[i,j]=n[i]
    er=np.maximum(np.diag(ko)-2*np.sum(u*kop,axis=1)+np.sum((u@kp)*u,axis=1),0)
    print(name,"kernel reconstruction error",round(float(np.sqrt(er.sum()/np.trace(ko))),5),
          "groups",np.bincount([len(g) for g in groups]).tolist(),
          "map range",np.round([u.min(),u.max()],3))
    return wp,bp,u,dp

def facility(cost,nper=64):
    n=len(cost);selected=[];counts=[0,0]
    best=np.full(n,np.inf)
    for it in range(2*nper):
        trial=np.minimum(best[:,None],cost).sum(0)
        trial[selected]=np.inf
        if counts[0]>=nper:trial[:n//2]=np.inf
        if counts[1]>=nper:trial[n//2:]=np.inf
        j=int(np.argmin(trial))
        selected.append(j);counts[j//(n//2)]+=1
        best=np.minimum(best,cost[:,j])
    old=float(best.sum())
    swaps=0
    for it in range(80):
        cs=cost[:,selected]
        nearest=cs.argmin(1)
        order=np.sort(cs,axis=1)
        first=order[:,0];second=order[:,1]
        current=float(first.sum())
        bestnew=current;choice=None
        for pos,a in enumerate(selected):
            rem=np.where(nearest==pos,second,first)
            trial=np.minimum(rem[:,None],cost).sum(0)
            trial[selected]=np.inf
            if a<n//2:trial[n//2:]=np.inf
            else:trial[:n//2]=np.inf
            b=int(np.argmin(trial))
            if trial[b]<bestnew-1e-10:
                bestnew=float(trial[b]);choice=(pos,b)
        if choice is None:break
        selected[choice[0]]=choice[1];swaps+=1
    print("late facility",round(old,5),"->",round(float(cost[:,selected].min(1).sum()),5),"swaps",swaps)
    return np.array(sorted(selected),dtype=int)

def residual_kernel(gh,k5,nh,n5):
    return gh+k5+.25*(np.outer(nh,n5)+np.outer(n5,nh))

def build(z):
    v={s:{key[2:]:z[key].copy() for key in z.files if key.startswith(s+"_")} for s in "AB"}
    w=np.concatenate([v[s]["c1_W"] for s in "AB"])
    b=np.concatenate([v[s]["c1_b"] for s in "AB"])
    d=desc(w,b,.8*np.ones((3,3))+.2*np.eye(3),2.)
    imp=np.concatenate([np.sqrt(np.sum(v[s]["c2_W"]**2,axis=(0,2,3))) for s in "AB"])*np.linalg.norm(d,axis=1)
    for a in [slice(0,48),slice(48,96)]:imp[a]/=imp[a].mean()
    w1,b1,u1,d1=merge_rows(w,b,d,imp,48,"shared c1")
    g1=kernel(d1)
    for j,s in enumerate("AB"):
        v[s]["c2_W"]=np.einsum('oihw,ij->ojhw',v[s]["c2_W"],u1[j*48:(j+1)*48],optimize=True)
    w=np.concatenate([v[s]["c2_W"] for s in "AB"])
    b=np.concatenate([v[s]["c2_b"] for s in "AB"])
    d=desc(w,b,g1,.75)
    imp=np.concatenate([np.sqrt(np.sum(v[s]["c3_W"]**2,axis=(0,2,3))) for s in "AB"])*np.linalg.norm(d,axis=1)
    for a in [slice(0,48),slice(48,96)]:imp[a]/=imp[a].mean()
    w2,b2,u2,d2=merge_rows(w,b,d,imp,48,"shared c2")
    g2=kernel(d2)
    for j,s in enumerate("AB"):
        v[s]["c3_W"]=np.einsum('oihw,ij->ojhw',v[s]["c3_W"],u2[j*48:(j+1)*48],optimize=True)
    w3=np.concatenate([v[s]["c3_W"] for s in "AB"])
    b3=np.concatenate([v[s]["c3_b"] for s in "AB"])
    w4=np.concatenate([v[s]["c4_W"] for s in "AB"])
    b4=np.concatenate([v[s]["c4_b"] for s in "AB"])
    d3=desc(w3,b3,g2,.75)
    n3=np.maximum(np.linalg.norm(d3,axis=1),1e-8)
    w3/=n3[:,None,None,None];b3/=n3
    w4*=n3[:,None,None,None]
    g3=kernel(d3/n3[:,None])
    c4=w4[:,0,:,0]
    q4=(c4@spatial(7,.8)@c4.T)*g3+np.outer(b4,b4)
    n4=np.sqrt(np.maximum(np.diag(q4),1e-16))
    w4/=n4[:,None,None,None];b4/=n4
    gh=kernel_gram(q4)/np.outer(n4,n4)
    w5=np.zeros((256,256,3,3));b5=np.concatenate([v[s]["c5_b"] for s in "AB"])/n4
    fw=np.zeros((128,256));fb=np.concatenate([v[s]["fc_b"] for s in "AB"])
    hw=np.zeros((12,128));hb=np.concatenate([v[s]["head_b"]-v[s]["head_b"].mean() for s in "AB"])
    av=np.concatenate([v[s]["att_v"] for s in "AB"])*n4
    for j,s in enumerate("AB"):
        a=slice(128*j,128*(j+1));f=slice(64*j,64*(j+1));h=slice(6*j,6*(j+1))
        w5[a,a]=v[s]["c5_W"]*n4[a][None,:,None,None]/n4[a][:,None,None,None]
        fw[f,a]=v[s]["fc_W"]*n4[a][None,:]
        hw[h,f]=v[s]["head_W"]-v[s]["head_W"].mean(0,keepdims=True)
    d5=desc(w5,b5,gh,.7);k5=kernel(d5)
    nh=np.sqrt(np.diag(gh));n5=np.sqrt(np.diag(k5))
    gr=residual_kernel(gh,k5,nh,n5)
    # Importance comes from outgoing coefficient path norms.
    imp_r=np.sum(fw**2,axis=0)
    imp_h=imp_r+np.einsum('o,oihw->i',imp_r,w5**2,optimize=True)
    dh=np.maximum(np.diag(gh)[:,None]-gh**2/np.diag(gh)[None,:],0)
    dr=np.maximum(np.diag(gr)[:,None]-gr**2/np.diag(gr)[None,:],0)
    cost=imp_h[:,None]*dh+imp_r[:,None]*dr
    for a in [slice(0,128),slice(128,256)]:cost[a]/=cost[a].mean()
    selected=facility(cost,64)
    ghp=gh[np.ix_(selected,selected)]
    uh,eh=project(gh,gh[:,selected],ghp,nh*.5,nh[selected]*.5,exact=selected)
    w5p=np.einsum('oihw,ij->ojhw',w5[selected],uh,optimize=True)
    b5p=b5[selected]
    # Compare original and reconstructed convolution coefficients in one common basis.
    embedded=np.zeros((128,256,3,3))
    embedded[:,selected]=w5p
    d5p=desc(embedded,b5p,gh,.7)
    k5p=kernel(d5p);k5cross=cross_kernel(d5,d5p)
    n5p=np.sqrt(np.diag(k5p));nhp=nh[selected]
    grp=residual_kernel(ghp,k5p,nhp,n5p)
    grcross=gh[:,selected]+k5cross+.25*(np.outer(nh,n5p)+np.outer(n5,nhp))
    mr=.5*(nh+n5);mrp=.5*(nhp+n5p)
    ur,er=project(gr,grcross,grp,mr,mrp)
    print("late h kernel error",round(float(np.sqrt(eh.sum()/np.trace(gh))),5),
          "late r kernel error",round(float(np.sqrt(er.sum()/np.trace(gr))),5),
          "selected A/B",sum(selected<128),sum(selected>=128),
          "map range h/r",np.round([uh.min(),uh.max(),ur.min(),ur.max()],3))
    fwp=fw@ur
    df=desc(fwp,fb,grp,1.)
    imp=np.linalg.norm(df,axis=1)*np.linalg.norm(hw,axis=0)
    for a in [slice(0,64),slice(64,128)]:imp[a]/=imp[a].mean()
    fwm,fbm,uf,dfp=merge_rows(fwp,fb,df,imp,64,"shared fc")
    ans={"c1_W":w1,"c1_b":b1,"c2_W":w2,"c2_b":b2,
         "c3_W":w3[selected],"c3_b":b3[selected],
         "c4_W":w4[selected],"c4_b":b4[selected],
         "c5_W":w5p,"c5_b":b5p,"att_v":.5*(av@ur),
         "fc_W":fwm,"fc_b":fbm,"head_W":hw@uf,"head_b":hb}
    maps={"u1":u1,"u2":u2,"selected":selected,"uh":uh,"ur":ur,"uf":uf}
    return ans,maps
'''
open("/work/shared_merge.py","w").write(code)
import sys
sys.path.insert(0,"/work")
exec(compile(code,"/work/shared_merge.py","exec"))
ans,maps=build(np.load("/work/sources.npz"))
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
np.savez("/work/shared_maps.npz",**maps)
print("Parameters",sum(v.size for v in ans.values()),"finite",all(np.isfinite(v).all() for v in ans.values()))
