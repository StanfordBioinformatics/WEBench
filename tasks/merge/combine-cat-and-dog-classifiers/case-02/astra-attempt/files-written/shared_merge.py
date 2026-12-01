
import numpy as np
from scipy.linalg import eigh, solve
from scipy.optimize import minimize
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
    # Optimize a Nyström reconstruction objective of a polynomial weight kernel.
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


def nystrom_select(kh,kr,wh,wr,initial,nper=64):
    n=len(kh)
    def residual(k,s):
        ki=k[:,s]
        inv=solve(k[np.ix_(s,s)]+1e-9*np.eye(len(s)),np.eye(len(s)),assume_a="pos")
        a=ki@inv
        e=k-a@ki.T
        return (e+e.T)/2,a,inv
    def value(s):
        eh,_,_=residual(kh,s);er,_,_=residual(kr,s)
        return float(wh@np.diag(eh)+wr@np.diag(er))
    selected=[];counts=[0,0];eh=kh.copy();er=kr.copy()
    for it in range(2*nper):
        gain=(wh[:,None]*eh**2).sum(0)/np.maximum(np.diag(eh),1e-14)
        gain+=(wr[:,None]*er**2).sum(0)/np.maximum(np.diag(er),1e-14)
        gain[selected]=-np.inf
        if counts[0]>=nper:gain[:n//2]=-np.inf
        if counts[1]>=nper:gain[n//2:]=-np.inf
        j=int(np.argmax(gain))
        selected.append(j);counts[j//(n//2)]+=1
        for e in [eh,er]:
            col=e[:,j].copy()
            e-=np.outer(col,col)/max(e[j,j],1e-14)
    if value(initial)<value(selected):selected=initial.tolist()
    start=value(selected)
    swaps=0
    for it in range(40):
        eh,ah,ih=residual(kh,selected)
        er,ar,ir=residual(kr,selected)
        current=float(wh@np.diag(eh)+wr@np.diag(er))
        best=current;choice=None
        for pos,a in enumerate(selected):
            ehrem=eh+np.outer(ah[:,pos],ah[:,pos])/ih[pos,pos]
            errem=er+np.outer(ar[:,pos],ar[:,pos])/ir[pos,pos]
            base=float(wh@np.diag(ehrem)+wr@np.diag(errem))
            gain=(wh[:,None]*ehrem**2).sum(0)/np.maximum(np.diag(ehrem),1e-14)
            gain+=(wr[:,None]*errem**2).sum(0)/np.maximum(np.diag(errem),1e-14)
            score=base-gain
            score[selected]=np.inf
            if a<n//2:score[n//2:]=np.inf
            else:score[:n//2]=np.inf
            b=int(np.argmin(score))
            if score[b]<best-1e-8:
                best=float(score[b]);choice=(pos,b)
        if choice is None:break
        selected[choice[0]]=choice[1];swaps+=1
    print("late weighted kernel selection",round(value(initial),6),"->",round(value(selected),6),
          "greedy start",round(start,6),"swaps",swaps)
    return np.array(sorted(selected),dtype=int)

def residual_kernel(gh,k5,nh,n5):
    return gh+k5+.25*(np.outer(nh,n5)+np.outer(n5,nh))

def build(z):
    v={s:{key[2:]:z[key].copy() for key in z.files if key.startswith(s+"_")} for s in "AB"}
    path={}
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
    w=np.concatenate([v[s]["c1_W"] for s in "AB"])
    b=np.concatenate([v[s]["c1_b"] for s in "AB"])
    d=desc(w,b,.8*np.ones((3,3))+.2*np.eye(3),2.)
    imp=np.concatenate([np.sqrt(path[s][0]) for s in "AB"])*np.linalg.norm(d,axis=1)
    for a in [slice(0,48),slice(48,96)]:imp[a]/=imp[a].mean()
    w1,b1,u1,d1=merge_rows(w,b,d,imp,48,"shared c1")
    g1=kernel(d1)
    for j,s in enumerate("AB"):
        v[s]["c2_W"]=np.einsum('oihw,ij->ojhw',v[s]["c2_W"],u1[j*48:(j+1)*48],optimize=True)
    w=np.concatenate([v[s]["c2_W"] for s in "AB"])
    b=np.concatenate([v[s]["c2_b"] for s in "AB"])
    d=desc(w,b,g1,.75)
    imp=np.concatenate([np.sqrt(path[s][1]) for s in "AB"])*np.linalg.norm(d,axis=1)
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
    pfc=np.sum(hw**2,axis=0)
    imp_r=.5*((pfc[:,None]*fw**2).sum(0)+np.sum((hw@fw)**2,axis=0))
    for a in [slice(0,128),slice(128,256)]:
        aa=av[a]**2
        imp_r[a]+=.1*imp_r[a].mean()*aa/max(aa.mean(),1e-15)
    imp_h=imp_r+np.einsum('o,oihw->i',imp_r,w5**2,optimize=True)
    dh=np.maximum(np.diag(gh)[:,None]-gh**2/np.diag(gh)[None,:],0)
    dr=np.maximum(np.diag(gr)[:,None]-gr**2/np.diag(gr)[None,:],0)
    cost=imp_h[:,None]*dh+imp_r[:,None]*dr
    wh=imp_h.copy();wr=imp_r.copy()
    for a in [slice(0,128),slice(128,256)]:
        scale=cost[a].mean()
        cost[a]/=scale;wh[a]/=scale;wr[a]/=scale
    selected0=facility(cost,64)
    selected1=nystrom_select(gh,gr,wh,wr,selected0,64)
    # Compare the two dictionaries after their actual coefficient projections.
    def dictionary_score(sel):
        hp=gh[np.ix_(sel,sel)]
        um,em=project(gh,gh[:,sel],hp,nh*.5,nh[sel]*.5,exact=sel)
        wp=np.einsum('oihw,ij->ojhw',w5[sel],um,optimize=True)
        emb=np.zeros((128,256,3,3));emb[:,sel]=wp
        dp=desc(emb,b5[sel],gh,.7)
        kp=kernel(dp);kc=cross_kernel(d5,dp)
        np_=np.sqrt(np.diag(kp));nh_=nh[sel]
        rp=residual_kernel(hp,kp,nh_,np_)
        rc=gh[:,sel]+kc+.25*(np.outer(nh,np_)+np.outer(n5,nh_))
        _,ee=project(gr,rc,rp,.5*(nh+n5),.5*(nh_+np_))
        return float(wh@em+wr@ee)
    sc0=dictionary_score(selected0);sc1=dictionary_score(selected1)
    selected=selected1 if sc1<sc0 else selected0
    print("projected dictionary weight objectives",round(sc0,6),round(sc1,6),
          "selected",1 if sc1<sc0 else 0)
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
