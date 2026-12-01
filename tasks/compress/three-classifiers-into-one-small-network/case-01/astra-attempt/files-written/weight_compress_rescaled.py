
import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
import json
from scipy.linalg import block_diag

D = np.load("/work/source_weights.npz")
U = np.load("/work/bias_directions.npz")
CM = np.load("/work/coefficient_metric.npz")
REF = np.load("/work/coefficient_references.npz")
REPORT = {}

def coords(h,w,d=1):
    return np.array([((y-h//2)*d,(x-w//2)*d) for y in range(h) for x in range(w)],float)

def spatial(a,b,ell):
    dist = np.sqrt(((a[:,None,:]-b[None,:,:])**2).sum(2))
    return np.exp(-dist/ell)

def cov(a,ell):
    return spatial(a,a,ell) + 1e-9*np.eye(len(a))

def features(w,uin,R,xy,ell):
    z = w.reshape(len(w),len(uin),len(xy))*uin[None,:,None]
    lc = np.linalg.cholesky(R+1e-8*np.eye(len(R)))
    ls = np.linalg.cholesky(cov(xy,ell))
    z = np.einsum("ncs,ct->nts",z,lc,optimize=True)
    return (z @ ls).reshape(len(w),-1)

def energy(w,uin,R,xy,ell):
    z=features(w,uin,R,xy,ell)
    return np.einsum("ni,ni->n",z,z)

def choose_length(w,uo,uin,R,xy):
    choices=[]
    for ell in [.5,.75,1.,1.5,2.,3.,4.,6.,8.]:
        e=energy(w,uin,R,xy,ell)
        score=np.var(np.log(np.maximum(e,1e-20)/(uo*uo)))
        choices.append((float(score),ell))
    return min(choices)[1]

def project(w,src,dst,ell):
    # Projection between coefficient spaces, constrained to preserve kernel sums.
    a=cov(dst,ell)
    cross=spatial(dst,src,ell)
    p=np.linalg.solve(a,cross)
    v=np.linalg.solve(a,np.ones(len(dst)))
    p += v[:,None]*((1-p.sum(0))/v.sum())[None,:]
    return np.einsum("ncs,ts->nct",w.reshape(len(w),w.shape[1],-1),p,optimize=True)


def resize_coefficients(w,src,dst):
    source=src.copy()
    for axis in range(2):
        old=max(float(np.max(np.abs(src[:,axis]))),1e-12)
        new=float(np.max(np.abs(dst[:,axis])))
        source[:,axis]*=new/old
    p=np.ones((len(dst),len(src)))
    for axis in range(2):
        if np.max(np.abs(dst[:,axis]))>0:
            p*=np.maximum(1-np.abs(dst[:,None,axis]-source[None,:,axis]),0)
    p/=p.sum(0,keepdims=True)
    return np.einsum("ncs,ts->nct",w.reshape(len(w),w.shape[1],-1),p,optimize=True)

def kmeans(x,weights,k,seed,restarts=16):
    rng=np.random.default_rng(seed)
    n=len(x)
    x2=np.einsum("ij,ij->i",x,x)
    weights=weights/weights.mean()
    best=None
    for trial in range(restarts):
        chosen=[int(rng.choice(n,p=weights/weights.sum()))]
        nearest=((x-x[chosen[0]])**2).sum(1)
        for _ in range(1,k):
            p=nearest*weights
            p[chosen]=0
            idx=int(rng.choice(n,p=p/p.sum())) if p.sum()>1e-20 else next(i for i in range(n) if i not in chosen)
            chosen.append(idx)
            nearest=np.minimum(nearest,((x-x[idx])**2).sum(1))
        centers=x[chosen].copy()
        prev=None
        for it in range(100):
            ds=np.maximum(x2[:,None]+(centers*centers).sum(1)[None,:]-2*x@centers.T,0)
            labels=ds.argmin(1)
            if prev is not None and np.array_equal(prev,labels):
                break
            prev=labels.copy()
            errors=ds[np.arange(n),labels]*weights
            used=set()
            for c in range(k):
                ids=np.flatnonzero(labels==c)
                if len(ids):
                    centers[c]=np.average(x[ids],axis=0,weights=weights[ids])
                else:
                    for idx in np.argsort(-errors):
                        if int(idx) not in used:
                            used.add(int(idx)); centers[c]=x[idx]; break
        ds=np.maximum(x2[:,None]+(centers*centers).sum(1)[None,:]-2*x@centers.T,0)
        labels=ds.argmin(1)
        if len(np.unique(labels)) != k:
            continue
        loss=float(np.sum(weights*ds[np.arange(n),labels]))
        if best is None or loss<best[0]:
            best=(loss,labels.copy())
    if best is None:
        raise RuntimeError("No complete clustering")
    return best[1],best[0]

def merge(name,w,b,uo,importance,uin,R,xy,ell,k,seed,
          original_energy=None,offset_in=None,coverage=None,center_bias=None):
    n,ci,ns=w.shape
    if offset_in is None:
        offset_in=np.zeros(ci)
    if coverage is None:
        coverage=np.ones(ns)
    if center_bias is None:
        center_bias=b+np.einsum("ncs,s,c->n",w,coverage,offset_in)
    z=features(w/uo[:,None,None],uin,R,xy,ell)
    x=np.column_stack([z,center_bias/uo])
    weights=np.maximum(importance*uo*uo,1e-12)
    labels,loss=kmeans(x,weights,k,seed)
    neww=np.empty((k,ci,ns))
    newb=np.empty(k)
    newu=np.empty(k)
    expansion=np.zeros((n,k))
    if original_energy is None:
        original_energy=energy(w,uin,R,xy,ell)
    gains=[]
    for c in range(k):
        ids=np.flatnonzero(labels==c)
        p=weights[ids]/weights[ids].sum()
        uc=float(p@uo[ids])
        wc=np.einsum("n,ncs->cs",p,w[ids]/uo[ids,None,None])
        ec=float(energy(wc[None],uin,R,xy,ell)[0])
        desired=float(p@(original_energy[ids]/(uo[ids]**2)))
        gain=float(np.clip(np.sqrt(desired/max(ec,1e-20)),1.,2.))
        wc=wc*uc*gain
        cb=uc*float(p@(center_bias[ids]/uo[ids]))
        neww[c]=wc
        newb[c]=cb-np.einsum("cs,s,c->",wc,coverage,offset_in)
        newu[c]=uc
        expansion[ids,c]=uo[ids]/uc
        gains.append(gain)
    znew=features(neww,uin,R,xy,ell)
    gram=znew@znew.T
    sn=np.sqrt(np.maximum(np.diag(gram),1e-20))
    gram=np.clip(gram/sn[:,None]/sn[None,:],-1.,1.)
    # Fixed PSD polynomial of a coefficient Gram matrix.
    rnew=.9*(.75*gram+.25*gram*gram)+.1*np.eye(k)
    # Convex two-anchor coefficient projection. Unit mass preserves the
    # parameter-derived cancellation direction exactly.
    center_parameters=newb+np.einsum("ncs,s,c->n",neww,coverage,offset_in)
    cx=np.column_stack([znew/newu[:,None],center_parameters/newu])
    cn=np.maximum(np.linalg.norm(cx,axis=1),1e-20)
    paircos=(cx@cx.T)/cn[:,None]/cn[None,:]
    expansions=np.zeros_like(expansion)
    split_count=0
    for row in range(n):
        distances=np.sum((cx-x[row])**2,axis=1)
        near=np.argsort(distances)[:min(8,k)]
        bestloss=float(distances[near[0]])
        best=[(int(near[0]),1.)]
        for aa in range(len(near)):
            for bb in range(aa+1,len(near)):
                a=int(near[aa]); bidx=int(near[bb])
                if paircos[a,bidx]<.5:
                    continue
                delta=cx[a]-cx[bidx]
                t=float(np.clip((x[row]-cx[bidx])@delta/max(delta@delta,1e-20),0.,1.))
                err=x[row]-(t*cx[a]+(1-t)*cx[bidx])
                loss=float(err@err)
                if loss<bestloss-1e-12:
                    bestloss=loss
                    best=[(a,t),(bidx,1-t)]
        if len(best)==2 and min(v for _,v in best)>1e-8:
            split_count+=1
        for c,co in best:
            expansions[row,c]+=uo[row]*co/newu[c]
    expansion=expansions
    assert np.allclose(expansion@newu,uo,rtol=1e-12,atol=1e-12)
    print(name,"two-anchor coefficient representations:",split_count,"/",n,flush=True)
    approx=expansion@features(neww,uin,R,xy,ell)
    old=features(w,uin,R,xy,ell)
    rel=float(np.sqrt(np.sum(importance[:,None]*(old-approx)**2)/
                      max(np.sum(importance[:,None]*old**2),1e-20)))
    REPORT[name]={"channels":[n,k],"metric_length":ell,"relative_weight_error":rel,
                  "cluster_size_range":[int(np.bincount(labels).min()),int(np.bincount(labels).max())],
                  "norm_gain_range":[float(min(gains)),float(max(gains))]}
    print(name,REPORT[name],flush=True)
    return neww,newb,newu,rnew,expansion

def late(j):
    w4=D[f"m{j}_conv4_w"]
    w5=D[f"m{j}_conv5_w"]
    w6=D[f"m{j}_conv6_w"]
    full4=np.zeros((96,96,3,3))
    for g in range(4):
        full4[24*g:24*(g+1),24*g:24*(g+1)]=w4[24*g:24*(g+1)]
    # Coefficients of 0.5 K6 K5 (I + 0.75 K4), with exact path-overlap counts.
    mass=np.zeros((128,96,9,9))
    for yy in range(7):
        a=yy-3
        for xx in range(7):
            b=xx-3
            p=w6[:,:,yy,0]@w5[:,:,0,xx]
            mass[:,:,yy+1,xx+1]+=.5*p*((8-abs(a))*(8-abs(b))/64.)
            for dy in range(-1,2):
                ny=max(0,8-(max(0,a,a+dy)-min(0,a,a+dy)))
                for dx in range(-1,2):
                    nx=max(0,8-(max(0,b,b+dx)-min(0,b,b+dx)))
                    mass[:,:,yy+1+dy,xx+1+dx]+=.375*(p@full4[:,:,dy+1,dx+1])*(ny*nx/64.)
    u5=U[f"m{j}_offset5"]
    xy6=coords(7,1)
    e6=REF[f"m{j}_e6"].copy()
    u6=REF[f"m{j}_u6"].copy()
    cover6=1-np.abs(xy6[:,0])/8
    center6=D[f"m{j}_conv6_b"]+np.einsum("ocs,s,c->o",w6.reshape(128,128,7),cover6,u5)
    a=D[f"m{j}_fc1_w"]
    weighted=a*u6[None,:]
    signed_mass=weighted.sum(1)
    coeff_norm=np.linalg.norm(weighted,axis=1)
    gate=np.clip(.5+.5*signed_mass/np.maximum(coeff_norm,1e-12),0.,1.)
    readout=(D[f"m{j}_fc2_w"]*gate[None,:])@a
    hb=D[f"m{j}_fc2_b"]+D[f"m{j}_fc2_w"]@(gate*D[f"m{j}_fc1_b"])
    readout-=readout.mean(0,keepdims=True)
    hb-=hb.mean()
    return mass,center6,e6,u6,readout,hb

def build(members,path,seed=2027):
    global REPORT
    REPORT={}
    late_parts=[late(j) for j in members]
    sal3=[]; sal2=[]; sal1=[]
    for j,lp in zip(members,late_parts):
        class_kernel=np.einsum("ko,oihw->kihw",lp[4],lp[0],optimize=True)
        a3=np.sum(class_kernel**2,axis=(0,2,3))
        a3=np.maximum(a3,.05*np.mean(a3))
        a2=np.einsum("o,oihw->i",a3,D[f"m{j}_conv3_w"]**2)
        a1=np.einsum("o,oihw->i",a2,D[f"m{j}_conv2_w"]**2)
        sal3.append(a3); sal2.append(a2); sal1.append(a1)
    out={}
    nmem=len(members)
    w1=np.concatenate([D[f"m{j}_conv1_w"] for j in members]).reshape(32*nmem,3,15)
    b1=np.concatenate([D[f"m{j}_conv1_b"] for j in members])
    u1=np.concatenate([U[f"m{j}_offset1"] for j in members])
    imp1=np.concatenate(sal1)
    rho=float(CM["rho"]); ell=float(CM["ell"])
    rgb=(1-rho)*np.eye(3)+rho*np.ones((3,3))
    c1,b1s,u1s,r1,m1=merge("c1",w1,b1,u1,imp1,np.ones(3),rgb,coords(3,5),ell,16,seed)
    out["c1_w"]=np.pad(c1.reshape(16,3,3,5),((0,0),(0,0),(1,1),(0,0)))
    out["c1_b"]=b1s

    w2=np.concatenate([np.einsum("oihw,ic->ochw",D[f"m{j}_conv2_w"],m1[32*t:32*(t+1)],optimize=True)
                       for t,j in enumerate(members)]).reshape(64*nmem,16,15)
    b2=np.concatenate([D[f"m{j}_conv2_b"] for j in members])
    u2=np.concatenate([U[f"m{j}_offset2"] for j in members])
    imp2=np.concatenate(sal2)
    ell2=choose_length(w2,u2,u1s,r1,coords(5,3))
    e2=energy(w2,u1s,r1,coords(5,3),ell2)
    wp2=resize_coefficients(w2,coords(5,3),coords(3,3))
    ell2out=.75*ell2
    c2,b2s,u2s,r2,m2=merge("c2",wp2,b2,u2,imp2,u1s,r1,coords(3,3),ell2out,32,seed+1,
                          original_energy=e2,offset_in=u1s)
    out["c2_w"]=c2.reshape(32,16,3,3); out["c2_b"]=b2s

    w3=np.concatenate([np.einsum("oihw,ic->ochw",D[f"m{j}_conv3_w"],m2[64*t:64*(t+1)],optimize=True)
                       for t,j in enumerate(members)]).reshape(96*nmem,32,9)
    b3=np.concatenate([D[f"m{j}_conv3_b"] for j in members])
    u3=np.concatenate([U[f"m{j}_offset3"] for j in members])
    imp3=np.concatenate(sal3)
    imp3=np.maximum(imp3,np.mean(imp3)*.05)
    ell3=choose_length(w3,u3,u2s,r2,coords(3,3,2))
    e3=energy(w3,u2s,r2,coords(3,3,2),ell3)
    wp3=w3.copy()
    ell3out=.5*ell3
    c3,b3s,u3s,r3,m3=merge("c3",wp3,b3,u3,imp3,u2s,r2,coords(3,3),ell3out,48,seed+2,
                          original_energy=e3,offset_in=u2s)
    out["c3_w"]=c3.reshape(48,32,3,3); out["c3_b"]=b3s

    dest=coords(3,3)
    cover=(1-np.abs(dest[:,0])/8)*(1-np.abs(dest[:,1])/8)
    allw=[]; allcb=[]; alle=[]; allu=[]; allhead=[]; allhb=[]
    for t,lp in enumerate(late_parts):
        mass,cb,e6,u6,head,hb=lp
        mapped=np.einsum("oihw,ic->ochw",mass,m3[96*t:96*(t+1)],optimize=True).reshape(128,48,81)
        projected=resize_coefficients(mapped,coords(9,9),dest)/cover[None,None,:]
        ep=energy(projected,u3s,r3,dest,1.5)
        gains=np.clip(np.sqrt(e6/np.maximum(ep,1e-20)),.25,4.)
        projected*=gains[:,None,None]
        print("late member",members[t],"coefficient norm correction",np.quantile(gains,[0,.5,1]),flush=True)
        allw.append(projected); allcb.append(cb); alle.append(e6); allu.append(u6)
        allhead.append(head/nmem); allhb.append(hb/nmem)
    w4=np.concatenate(allw); cb4=np.concatenate(allcb)
    u4=np.concatenate(allu); e4=np.concatenate(alle)
    head=np.concatenate(allhead,axis=1)
    imp4=np.sum(head*head,axis=0)
    c4,b4s,u4s,r4,m4=merge("c4",w4,np.zeros(len(w4)),u4,imp4,u3s,r3,dest,1.5,64,seed+3,
                          original_energy=e4,offset_in=u3s,coverage=cover,center_bias=cb4)
    out["c4_w"]=c4.reshape(64,48,3,3); out["c4_b"]=b4s
    out["fc_w"]=head@m4
    out["fc_b"]=np.sum(allhb,axis=0)
    out={k:np.asarray(v,dtype=np.float64) for k,v in out.items()}
    assert sum(v.size for v in out.values())==48090
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(path,**out)
    Path=__import__("pathlib").Path
    Path(path+".json").write_text(json.dumps(REPORT,indent=2))
    print("SAVED",path,"numbers",sum(v.size for v in out.values()),flush=True)
    for k,v in out.items():
        print(k,v.shape,"norm",float(np.linalg.norm(v)),"maxabs",float(np.max(np.abs(v))),flush=True)
    return REPORT

if __name__=="__main__":
    build([0,1,2],"/work/answer.npz")
