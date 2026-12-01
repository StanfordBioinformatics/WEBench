# WHY: Define and construct a merge using only weight geometry, clustering, and nonnegative weight reconstruction.
import os
code = r'''
import numpy as np
from scipy.linalg import eigh

def psqrt(g):
    d,v=eigh((g+g.T)/2)
    return (v*np.sqrt(np.maximum(d,0)))@v.T

def spatial(n,ell):
    d=np.arange(n)[:,None]-np.arange(n)[None,:]
    return .9*np.exp(-.5*(d/ell)**2)+.1*np.eye(n)

def desc(w,b,g,ell=1.0):
    if w.ndim==2: w=w[:,:,None,None]
    a=np.einsum('oihw,ij->ojhw',w,psqrt(g),optimize=True)
    a=np.einsum('oihw,hk,wl->oikl',a,psqrt(spatial(w.shape[2],ell)),psqrt(spatial(w.shape[3],ell)),optimize=True)
    return np.concatenate([a.reshape(len(w),-1),b[:,None]],1)

def kernel(d):
    q=d@d.T
    return kernel_gram(q)

def kernel_gram(q):
    n=np.sqrt(np.maximum(np.diag(q),1e-20))
    c=np.clip(q/np.outer(n,n),-1,1)
    return np.outer(n,n)*((1+c)/2)**2

def cluster(d,importance,k):
    n=np.maximum(np.linalg.norm(d,axis=1),1e-12)
    x=d/n[:,None]
    p=np.maximum(importance,1e-10)
    p=p/np.mean(p)
    groups=[[i] for i in range(len(d))]
    mass=p.copy()
    sums=x*p[:,None]
    live=np.ones(len(d),bool)
    while live.sum()>k:
        ix=np.flatnonzero(live)
        center=sums[ix]/mass[ix,None]
        q=center@center.T
        ds=np.maximum(np.diag(q)[:,None]+np.diag(q)[None,:]-2*q,0)
        cost=ds*(mass[ix,None]*mass[ix][None,:])/(mass[ix,None]+mass[ix][None,:])
        np.fill_diagonal(cost,np.inf)
        ia,ib=np.unravel_index(np.argmin(cost),cost.shape)
        a,b=int(ix[ia]),int(ix[ib])
        if a>b:a,b=b,a
        groups[a]+=groups[b];groups[b]=[]
        mass[a]+=mass[b];sums[a]+=sums[b];live[b]=False
    groups=[groups[i] for i in np.flatnonzero(live)]
    return groups,n,p

def nonnegative_map(d, proto, initial, ridge=.10, mass_penalty=1., target_mass=None, exact=None):
    # All targets are coefficient descriptors, never observations or activations.
    a=proto@proto.T
    b=d@proto.T
    scale=max(float(np.median(np.diag(a))),1e-12)
    reg=ridge*scale
    a=a+reg*np.eye(len(proto))
    b=b+reg*initial
    if target_mass is not None:
        lam=mass_penalty*scale
        a=a+lam*np.ones_like(a)
        b=b+lam*target_mass[:,None]
    u=initial.copy()
    gradient=u@a-b
    for it in range(500):
        largest=0.
        for j in range(len(proto)):
            old=u[:,j].copy()
            u[:,j]=np.maximum(0.,old-gradient[:,j]/a[j,j])
            delta=u[:,j]-old
            gradient+=delta[:,None]*a[j][None,:]
            largest=max(largest,float(np.max(np.abs(delta))))
        if largest<1e-9:break
    if exact is not None:
        u[exact,:]=np.eye(len(exact))
    return u

def merge_dense_rows(w,b,d,importance,k,name):
    groups,n,p=cluster(d,importance,k)
    m=np.zeros((k,len(d)))
    init=np.zeros((len(d),k))
    for j,g in enumerate(groups):
        wt=p[g]/p[g].sum()
        v=(wt[:,None]*(d[g]/n[g,None])).sum(0)
        scale=max(np.linalg.norm(v),1e-12)
        m[j,g]=wt/n[g]/scale
        init[g,j]=1.
    wm=np.einsum('ji,i...->j...',m,w)
    bm=m@b
    proto=m@d
    un=nonnegative_map(d/n[:,None],proto,init,ridge=.12,mass_penalty=1.,target_mass=np.ones(len(d)))
    u=un*n[:,None]
    err=np.linalg.norm(d-u@proto)/np.linalg.norm(d)
    print(name,"groups",np.bincount([len(g) for g in groups]).tolist(),"coefficient relative error",round(float(err),5))
    return wm,bm,u,proto

def merge_late_branch(v,g2,source,k=64,kf=32):
    # Exact positive rescalings first put depthwise paths in comparable gauges.
    d3=desc(v["c3_W"],v["c3_b"],g2,.75)
    n3=np.maximum(np.linalg.norm(d3,axis=1),1e-8)
    v["c3_W"]=v["c3_W"]/n3[:,None,None,None]
    v["c3_b"]=v["c3_b"]/n3
    v["c4_W"]=v["c4_W"]*n3[:,None,None,None]
    g3=kernel(d3/n3[:,None])
    w4=v["c4_W"][:,0,:,0]
    q4=(w4@spatial(7,.8)@w4.T)*g3+np.outer(v["c4_b"],v["c4_b"])
    n4=np.sqrt(np.maximum(np.diag(q4),1e-16))
    v["c4_W"]/=n4[:,None,None,None]
    v["c4_b"]/=n4
    v["c5_W"]=v["c5_W"]*n4[None,:,None,None]/n4[:,None,None,None]
    v["c5_b"]/=n4
    v["fc_W"]*=n4[None,:]
    v["att_v"]*=n4
    gh=kernel_gram(q4)/np.outer(n4,n4)
    d5=desc(v["c5_W"],v["c5_b"],gh,.7)
    ratio=1.+np.sum(v["c5_W"]**2)/np.sum(v["fc_W"]**2)
    dj=np.concatenate([np.sqrt(ratio)*psqrt(gh),d5],axis=1)
    out=np.linalg.norm(v["fc_W"],axis=0)
    importance=np.linalg.norm(dj,axis=1)*out
    groups,n,p=cluster(dj,importance,k)
    selected=[]
    for g in groups:
        xn=dj[g]/n[g,None]
        center=np.sum(xn*p[g,None],axis=0)/p[g].sum()
        # Select an actual channel, leaving its two nonlinear depthwise stages intact.
        selected.append(g[int(np.argmax(xn@center))])
    selected=np.array(selected,dtype=int)
    init=np.zeros((len(dj),k))
    for j,g in enumerate(groups):
        init[g,j]=np.maximum((dj[g]@dj[selected[j]])/(dj[selected[j]]@dj[selected[j]]),0)
    uh=nonnegative_map(dj,dj[selected],init,ridge=.035,mass_penalty=.3,
                       target_mass=np.ones(len(dj)),exact=selected)
    print(source,"late coefficient error",round(float(np.linalg.norm(dj-uh@dj[selected])/np.linalg.norm(dj)),5),
          "h ratio",round(float(ratio),4),"map mass range",np.round(np.quantile(uh.sum(1),[0,.5,1]),3))
    outv={}
    for key in ["c3_W","c3_b","c4_W","c4_b"]:
        outv[key]=v[key][selected].copy()
    outv["c5_W"]=np.einsum('oihw,ij->ojhw',v["c5_W"][selected],uh,optimize=True)
    outv["c5_b"]=v["c5_b"][selected].copy()
    outv["fc_W"]=v["fc_W"]@uh
    outv["fc_b"]=v["fc_b"].copy()
    outv["att_v"]=v["att_v"]@uh
    ghnew=gh[np.ix_(selected,selected)]
    d5new=desc(outv["c5_W"],outv["c5_b"],ghnew,.7)
    # Additive geometry for the two residual summands.
    gr=ghnew+kernel(d5new)
    df=desc(outv["fc_W"],outv["fc_b"],gr,1.)
    head=v["head_W"]-v["head_W"].mean(axis=0,keepdims=True)
    imp=np.linalg.norm(df,axis=1)*np.linalg.norm(head,axis=0)
    fw,fb,uf,dfnew=merge_dense_rows(outv["fc_W"],outv["fc_b"],df,imp,kf,source+" fc")
    outv["fc_W"]=fw;outv["fc_b"]=fb
    outv["head_W"]=head@uf
    outv["head_b"]=v["head_b"]-v["head_b"].mean()
    return outv,{"selected":selected,"uh":uh,"uf":uf}

def build(z):
    sources={s:{key[2:]:z[key].copy() for key in z.files if key.startswith(s+"_")} for s in "AB"}
    w=np.concatenate([sources[s]["c1_W"] for s in "AB"])
    b=np.concatenate([sources[s]["c1_b"] for s in "AB"])
    d=desc(w,b,.8*np.ones((3,3))+.2*np.eye(3),2.)
    importance=np.concatenate([np.sqrt(np.sum(sources[s]["c2_W"]**2,axis=(0,2,3))) for s in "AB"])*np.linalg.norm(d,axis=1)
    w1,b1,u1,d1=merge_dense_rows(w,b,d,importance,48,"shared c1")
    g1=kernel(d1)
    for j,s in enumerate("AB"):
        sources[s]["c2_W"]=np.einsum('oihw,ij->ojhw',sources[s]["c2_W"],u1[j*48:(j+1)*48],optimize=True)
    w=np.concatenate([sources[s]["c2_W"] for s in "AB"])
    b=np.concatenate([sources[s]["c2_b"] for s in "AB"])
    d=desc(w,b,g1,.75)
    importance=np.concatenate([np.sqrt(np.sum(sources[s]["c3_W"]**2,axis=(0,2,3))) for s in "AB"])*np.linalg.norm(d,axis=1)
    w2,b2,u2,d2=merge_dense_rows(w,b,d,importance,48,"shared c2")
    g2=kernel(d2)
    late={}
    maps={"u1":u1,"u2":u2}
    for j,s in enumerate("AB"):
        sources[s]["c3_W"]=np.einsum('oihw,ij->ojhw',sources[s]["c3_W"],u2[j*48:(j+1)*48],optimize=True)
        late[s],info=merge_late_branch(sources[s],g2,s)
        for key,val in info.items():maps[s+"_"+key]=val
    ans={"c1_W":w1,"c1_b":b1,"c2_W":w2,"c2_b":b2}
    for key in ["c3_W","c3_b","c4_W","c4_b"]:
        ans[key]=np.concatenate([late[s][key] for s in "AB"])
    ans["c5_W"]=np.zeros((128,128,3,3))
    ans["c5_b"]=np.concatenate([late[s]["c5_b"] for s in "AB"])
    ans["att_v"]=.5*np.concatenate([late[s]["att_v"] for s in "AB"])
    ans["fc_W"]=np.zeros((64,128))
    ans["fc_b"]=np.concatenate([late[s]["fc_b"] for s in "AB"])
    ans["head_W"]=np.zeros((12,64))
    ans["head_b"]=np.concatenate([late[s]["head_b"] for s in "AB"])
    for j,s in enumerate("AB"):
        ans["c5_W"][j*64:(j+1)*64,j*64:(j+1)*64]=late[s]["c5_W"]
        ans["fc_W"][j*32:(j+1)*32,j*64:(j+1)*64]=late[s]["fc_W"]
        ans["head_W"][j*6:(j+1)*6,j*32:(j+1)*32]=late[s]["head_W"]
    return ans,maps
'''
open("/work/merge_weights.py","w").write(code)
exec(compile(code,"/work/merge_weights.py","exec"))
z=np.load("/work/sources.npz")
ans,maps=build(z)
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
np.savez("/work/merge_maps.npz",**maps)
print("Saved",sum(v.size for v in ans.values()),"parameters.")
for k,v in ans.items():
    print(k,v.shape,"norm",round(float(np.linalg.norm(v)),4),"finite",bool(np.isfinite(v).all()))
