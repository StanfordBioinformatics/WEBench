
import numpy as np
from scipy.optimize import nnls
from pathlib import Path
Z=np.load("/work/source_weights.npz")
G=np.load("/work/coefficient_gauges.npz")

def get(j,name):
    return np.array(Z[f"m{j}_{name}"],dtype=np.float64)

def spatial_metric(h,w,length):
    yy,xx=np.meshgrid(np.arange(h),np.arange(w),indexing="ij")
    p=np.stack([yy.ravel(),xx.ravel()],1)
    dist=((p[:,None]-p[None,:])**2).sum(-1)
    return .05*np.eye(h*w)+.95*np.exp(-dist/(2*length**2))

def root(C):
    ev,U=np.linalg.eigh(C)
    return U*np.sqrt(np.maximum(ev,1e-10))[None,:]

def metric_features(w, beta, first=False, channel_metric=None):
    n,c,h,k=w.shape
    if first:
        C=np.kron(.2*np.eye(c)+.8*np.ones((c,c)),spatial_metric(h,k,2.0))
    else:
        if channel_metric is None:
            channel_metric=np.eye(c)
        C=np.kron(channel_metric,spatial_metric(h,k,.8))
    T=root(C)
    X=np.c_[w.reshape(n,-1),beta]
    F=np.c_[w.reshape(n,-1)@T,beta]
    return X,F

def conic_cluster(X,F,importance,k,seed,starts=18):
    rng=np.random.default_rng(seed)
    n,d=F.shape
    importance=np.maximum(importance,1e-12)
    importance/=importance.mean()
    norms2=np.sum(F*F,axis=1)
    best=None
    for trial in range(starts):
        centers=[]
        residual=norms2.copy()
        for t in range(k):
            p=importance*np.maximum(residual,1e-20)
            ix=rng.choice(n,p=p/p.sum())
            u=F[ix]/max(np.linalg.norm(F[ix]),1e-12)
            centers.append(u)
            residual=np.minimum(residual,norms2-np.maximum(F@u,0)**2)
        U=np.array(centers)
        old=None
        for it in range(45):
            dots=np.maximum(F@U.T,0)
            labels=dots.argmax(1)
            if old is not None and np.array_equal(old,labels):
                break
            old=labels.copy()
            for t in range(k):
                ids=np.flatnonzero(labels==t)
                if len(ids)==0:
                    loss=importance*(norms2-np.max(dots,axis=1)**2)
                    ix=int(np.argmax(loss))
                    U[t]=F[ix]/max(np.linalg.norm(F[ix]),1e-12)
                    continue
                A=F[ids]
                imp=importance[ids]
                u=U[t]
                for _ in range(16):
                    a=np.maximum(A@u,0)
                    v=(imp*a)@A
                    vn=np.linalg.norm(v)
                    if vn<1e-20:
                        break
                    v/=vn
                    if np.linalg.norm(v-u)<1e-7:
                        u=v
                        break
                    u=v
                U[t]=u
        dots=np.maximum(F@U.T,0)
        labels=dots.argmax(1)
        loss=float(np.sum(importance*(norms2-dots[np.arange(n),labels]**2)))
        if best is None or loss<best[0]:
            best=(loss,U.copy(),labels.copy())
    loss,U,labels=best
    P=np.zeros((k,X.shape[1]))
    Q=np.zeros((k,F.shape[1]))
    D=np.zeros((n,k))
    for t in range(k):
        ids=np.flatnonzero(labels==t)
        if not len(ids):
            continue
        a=np.maximum(F[ids]@U[t],0)
        imp=importance[ids]
        target_norm=np.sqrt(np.sum(imp*norms2[ids])/imp.sum())
        den=np.sum(imp*a*a)
        P[t]=((imp*a)@X[ids])/max(den,1e-20)*target_norm
        Q[t]=((imp*a)@F[ids])/max(den,1e-20)*target_norm
        D[ids,t]=a/max(target_norm,1e-20)
    if k<64:
        qnorm=np.maximum(np.linalg.norm(Q,axis=1),1e-12)
        fnorm=np.maximum(np.linalg.norm(F,axis=1),1e-12)
        cosine=(F@Q.T)/(fnorm[:,None]*qnorm[None,:])
        for i in range(n):
            old=D[i].copy()
            ids=np.argsort(-cosine[i])[:3]
            ids=ids[cosine[i,ids]>=.5]
            ids=np.unique(np.r_[ids,np.flatnonzero(old)])
            if len(ids)<2:
                continue
            coef,_=nnls(Q[ids].T,F[i])
            cap=max(1.,old.sum())
            if coef.sum()>cap:
                coef*=cap/coef.sum()
            new=np.zeros(k); new[ids]=coef
            if np.linalg.norm(F[i]-new@Q)<np.linalg.norm(F[i]-old@Q):
                D[i]=new
        loss=float(np.sum(importance*np.sum((F-D@Q)**2,axis=1)))
    rel=loss/max(float(np.sum(importance*norms2)),1e-20)
    return P,D,rel

def compact_kernel(w,oh=3,ow=3):
    # Sum coefficients in spatial bins: this preserves the DC kernel sum.
    h,k=w.shape[-2:]
    out=np.zeros((*w.shape[:2],oh,ow))
    iy=np.minimum(np.arange(h)*oh//h,oh-1)
    ix=np.minimum(np.arange(k)*ow//k,ow-1)
    for y in range(h):
        for x in range(k):
            out[:,:,iy[y],ix[x]]+=w[:,:,y,x]
    return out

def compose(A,B):
    # A after B, both stride-one cross-correlation coefficient tensors.
    no,nm,ha,wa=A.shape
    _,ni,hb,wb=B.shape
    C=np.zeros((no,ni,ha+hb-1,wa+wb-1))
    for ya in range(ha):
        for xa in range(wa):
            for yb in range(hb):
                for xb in range(wb):
                    C[:,:,ya+yb,xa+xb]+=A[:,:,ya,xa]@B[:,:,yb,xb]
    return C

def tail(j):
    mu3=G[f"m{j}_before4"]
    mu4=G[f"m{j}_before5"]
    mu5=G[f"m{j}_before6"]
    R=np.zeros((96,96,3,3))
    small=get(j,"conv4_w")
    for g in range(4):
        R[g*24:(g+1)*24,g*24:(g+1)*24]=small[g*24:(g+1)*24]
    R[:,:,1,1]+=np.eye(96)
    w5=get(j,"conv5_w"); w6=get(j,"conv6_w")
    # Fixed affine replacements for the two omitted rectifiers.
    a4=.8
    a5=.5
    K=a4*a5*compose(w6,compose(w5,R))
    b4=a4*get(j,"conv4_b")+mu4-a4*mu3
    b5=a5*(w5.sum((2,3))@b4+get(j,"conv5_b"))+mu5
    b=get(j,"conv6_b")+w6.sum((2,3))@b5
    terminal_norm=np.linalg.norm((w6*mu5[None,:,None,None]).reshape(128,-1),axis=1)
    mu6=np.clip(.3*terminal_norm/np.median(terminal_norm),.15,.6)
    f1=get(j,"fc1_w"); f2=get(j,"fc2_w")
    rownorm=np.linalg.norm(f1,axis=1)
    # Fixed gate rule from the balance of head coefficients, not from activations.
    gate=np.clip(.5+.25*f1.sum(1)/np.maximum(rownorm,1e-12),.05,.95)
    H=f2@(gate[:,None]*f1)
    hb=get(j,"fc2_b")+f2@(gate*get(j,"fc1_b")+.15*rownorm)
    return K,b,mu6,H,hb,terminal_norm,R

def channel_metric(w):
    F=w.reshape(w.shape[0],-1)
    F=F/np.maximum(np.linalg.norm(F,axis=1,keepdims=True),1e-12)
    return .75*np.eye(len(F))+.25*(F@F.T)


def head_tail(j):
    K,b,mu6,_,_,_,R=tail(j)
    f1=get(j,"fc1_w")
    f2=get(j,"fc2_w")
    mu5=G[f"m{j}_before6"]
    # Keep the final head rectifier; replace the intervening conv6 rectifier
    # by the fixed affine rule z -> 0.5*z + mu6.
    Khead=.5*np.einsum("ho,oiyx->hiyx",f1,K,optimize=True)
    bhead=f1@(.5*b+mu6)+get(j,"fc1_b")
    direct=.5*np.einsum("ho,oiyx->hiyx",f1,get(j,"conv6_w"),optimize=True)
    terminal_norm=np.linalg.norm(
        (direct*mu5[None,:,None,None]).reshape(128,-1),axis=1)
    gauge=np.maximum(.3*np.linalg.norm(f1,axis=1),.05)
    return Khead,bhead,gauge,f2,get(j,"fc2_b"),terminal_norm,R

def build(members,output,starts=18):
    tails={j:head_tail(j) for j in members}
    mus={}
    importance={}
    for j in members:
        mus[j]=[G[f"m{j}_before2"],G[f"m{j}_before3"],
                G[f"m{j}_before4"],tails[j][2]]
        K,b,mu6,H,hb,tn,R=tails[j]
        phead=np.sum((H-H.mean(0))**2,axis=0)+1e-8
        p6=.25*np.sum(phead[:,None]*get(j,"fc1_w")**2,axis=0)
        p5=np.einsum("o,oihw->i",p6,get(j,"conv6_w")**2)
        p4=np.einsum("o,oihw->i",p5,get(j,"conv5_w")**2)
        p3=np.einsum("o,oihw->i",p4,R**2)
        p2=np.einsum("o,oihw->i",p3,get(j,"conv3_w")**2)
        p1=np.einsum("o,oihw->i",p2,get(j,"conv2_w")**2)
        importance[j]=[p1,p2,p3,phead]
    Ds={}
    result={}
    losses=[]
    prev_metric=None
    for layer,width in [(1,16),(2,32),(3,48),(4,64)]:
        allw=[]; allbeta=[]; allimp=[]; slices={}
        offset=0
        scale_report=[]
        for j in members:
            muout=mus[j][layer-1]
            if layer==1:
                w=get(j,"conv1_w")/muout[:,None,None,None]
                b=get(j,"conv1_b")/muout
                beta=b-.25*w.sum((1,2,3))
            else:
                muin=mus[j][layer-2]
                if layer<4:
                    source_w=get(j,f"conv{layer}_w")
                    source_b=get(j,f"conv{layer}_b")
                    original=source_w*muin[None,:,None,None]/muout[:,None,None,None]
                    norm_goal=np.linalg.norm(original.reshape(len(muout),-1),axis=1)
                else:
                    source_w,source_b,_,_,_,tn,_=tails[j]
                    original=source_w*muin[None,:,None,None]/muout[:,None,None,None]
                    norm_goal=tn/muout
                beta=source_b/muout+original.sum((1,2,3))
                w=np.einsum("oihw,ik->okhw",original,Ds[j],optimize=True)
                if layer==2 or layer==4:
                    w=compact_kernel(w)
                # conv3's coefficient array is retained, with the target's stated dilation.
                norm_now=np.linalg.norm(w.reshape(len(muout),-1),axis=1)
                scale=np.clip(norm_goal/np.maximum(norm_now,1e-12),.1,3.)
                w*=scale[:,None,None,None]
                scale_report.extend(scale.tolist())
            imp=importance[j][layer-1]*muout**2
            imp/=imp.mean()
            allw.append(w); allbeta.append(beta); allimp.append(imp)
            slices[j]=slice(offset,offset+len(muout)); offset+=len(muout)
        w=np.concatenate(allw); beta=np.concatenate(allbeta)
        X,F=metric_features(w,beta,first=(layer==1),channel_metric=prev_metric)
        P,D,loss=conic_cluster(X,F,np.concatenate(allimp),width,
                              seed=1027+layer,starts=starts)
        proto=P[:,:-1].reshape(width,*w.shape[1:])
        betap=P[:,-1]
        if layer==1:
            bias=betap+.25*proto.sum((1,2,3))
            padded=np.zeros((16,3,5,5))
            padded[:,:,1:4,:]=proto
            result["c1_w"]=padded
        else:
            bias=betap-proto.sum((1,2,3))
            result[f"c{layer}_w"]=proto
        result[f"c{layer}_b"]=bias
        Ds={j:D[slices[j]].copy() for j in members}
        prev_metric=channel_metric(proto)
        losses.append(loss)
        print("members",members,"layer",layer,"coefficient loss fraction",round(loss,5),
              "decoder sums",np.round(np.quantile(D.sum(1),[.1,.5,.9]),3),
              "norm scales",np.round(np.quantile(scale_report,[.1,.5,.9]),3) if scale_report else [])
    fc=np.zeros((10,64)); fb=np.zeros(10)
    for j in members:
        _,_,mu6,H,hb,_,_=tails[j]
        Hn=H*mu6[None,:]
        fc+=Hn@Ds[j]/len(members)
        fb+=hb/len(members)
    # Remove only class-common coefficients, which cannot change argmax.
    result["fc_w"]=fc-fc.mean(0,keepdims=True)
    result["fc_b"]=fb-fb.mean()
    np.savez(output,**{k:np.asarray(v,dtype=np.float64) for k,v in result.items()})
    print("saved",output,"parameters",sum(a.size for a in result.values()),
          "finite",all(np.isfinite(a).all() for a in result.values()))
    return losses

if __name__=="__main__":
    build([0,1,2],"/work/answer.npz")
