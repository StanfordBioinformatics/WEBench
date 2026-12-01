
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import eigh
from weight_ops import spatial_design, expand_group

def root(a):
    e,v=eigh((a+a.T)*.5)
    return (v*np.sqrt(np.maximum(e,1e-10)))@v.T

def whiten(w,C,Q):
    return np.einsum("oik,ij,kl->ojl",w,root(C),root(Q),optimize=True).reshape(w.shape[0],-1)

def actual_dc(w,hw,stride=1,dilation=1,footprint=None):
    # Average of coefficient sums, including zero-padding, not an image evaluation.
    O,I,kh,kw=w.shape
    H,W=hw
    OH,OW=H//stride,W//stride
    yy,xx=np.mgrid[:OH,:OW]
    f=np.zeros((kh,kw))
    if footprint is None: footprint=[(0,0,1.)]
    for a in range(kh):
        for b in range(kw):
            for dy,dx,c in footprint:
                y=yy*stride+(a-kh//2)*dilation+dy
                x=xx*stride+(b-kw//2)*dilation+dx
                f[a,b]+=c*np.mean((y>=0)&(y<H)&(x>=0)&(x<W))
    return np.einsum("oihw,hw->oi",w,f)

def medoids(F, importance, count, groups=1):
    n=F.shape[0]
    lengths=np.linalg.norm(F,axis=1)
    V=F/np.maximum(lengths[:,None],1e-12)
    corr=np.clip(V@V.T,-1,1)
    dist=1-np.maximum(corr,0)**2
    selected=[]
    for g in range(groups):
        ids=np.arange(g*n//groups,(g+1)*n//groups)
        D=dist[np.ix_(ids,ids)]
        imp=importance[ids]
        best=np.ones(len(ids))
        local=[]
        for j in range(count//groups):
            gains=((best[:,None]-np.minimum(best[:,None],D))*imp[:,None]).sum(0)
            if local:gains[local]=-np.inf
            pick=int(np.argmax(gains))
            local.append(pick)
            best=np.minimum(best,D[:,pick])
        # Deterministic exchanges scored only by coefficient-space distance.
        for it in range(8):
            changed=False
            for j in range(len(local)):
                others=local[:j]+local[j+1:]
                base=np.min(D[:,others],axis=1) if others else np.ones(len(ids))
                costs=(np.minimum(base[:,None],D)*imp[:,None]).sum(0)
                costs[others]=np.inf
                k=int(np.argmin(costs))
                if costs[k]+1e-12<costs[local[j]]:
                    local[j]=k
                    changed=True
            if not changed:break
        selected.extend(ids[local].tolist())
    return np.array(sorted(selected)), V, corr

def embedding(F, importance, m, count, groups=1, sparse=3):
    if count==len(m): return np.arange(len(m)),np.eye(len(m)),0.
    sel,V,corr=medoids(F,importance,count,groups)
    R=np.zeros((len(m),count))
    selected_set=set(sel.tolist())
    for i in range(len(m)):
        if i in selected_set:
            R[i,np.flatnonzero(sel==i)[0]]=1
            continue
        valid=np.arange(count)
        if groups>1:
            valid=valid[(sel//(len(m)//groups))==(i//(len(m)//groups))]
        order=valid[np.argsort(corr[i,sel[valid]])[::-1]]
        order=order[corr[i,sel[order]]>.05][:sparse]
        if len(order):
            # NNLS matches normalized parameter rows, with fixed ridge shrinkage.
            A=V[sel[order]].T
            coeff=nnls(np.vstack([A,np.sqrt(.025)*np.eye(len(order))]),
                       np.r_[V[i],np.zeros(len(order))])[0]
            R[i,order]=coeff*m[i]/m[sel[order]]
    # Normalized parameter-row reconstruction diagnostic.
    Rn=R*m[sel][None,:]/m[:,None]
    error=np.sum(importance*np.sum((V-Rn@V[sel])**2,axis=1))/np.sum(importance)
    return sel,R,float(error)

def depthwise(w,C,Q,importance,iters=80):
    O,I,K=w.shape
    L=root(Q)
    X=w@L
    imp=importance/np.mean(importance)
    P=np.zeros((O,I))
    D=np.zeros((I,K))
    for i in range(I):
        u,s,vh=np.linalg.svd(X[:,i,:]*np.sqrt(imp[:,None]),full_matrices=False)
        D[i]=vh[0]
        P[:,i]=X[:,i,:]@D[i]
    last=np.inf
    for it in range(iters):
        H=C*(D@D.T)
        B=np.einsum("oik,ij,jk->oj",X,C,D,optimize=True)
        P=np.linalg.solve(H+1e-7*np.trace(H)/I*np.eye(I),B.T).T
        PP=P.T@(imp[:,None]*P)
        H2=C*PP
        B2=np.einsum("oi,oik,ij,o->jk",P,X,C,imp,optimize=True)
        # Above contraction needs P[o,j], not P[o,i].
        B2=np.einsum("oj,oik,ij,o->jk",P,X,C,imp,optimize=True)
        D=np.linalg.solve(H2+1e-7*np.trace(H2)/I*np.eye(I),B2)
        dn=np.linalg.norm(D,axis=1)
        D/=np.maximum(dn[:,None],1e-12)
        P*=dn[None,:]
        if it%5==4 or it==iters-1:
            E=X-P[:,:,None]*D[None,:,:]
            loss=np.einsum("oik,ij,ojk,o->",E,C,E,imp,optimize=True)
            if abs(last-loss)<1e-8*max(1.,last if np.isfinite(last) else 1.):break
            last=loss
    unwhite=np.linalg.solve(L,D.T).T
    denom=np.einsum("oik,ij,ojk,o->",X,C,X,imp,optimize=True)
    return P,unwhite,float(loss/denom)

def build(outpath, pool_gain=1.75, channel_mix=.5, restore_power=.75,
          head="soft", attention_scale=1., verbose=True, fitted_stem=False,
          schur_metric=False, gain_cap=1.8):
    z=np.load("/work/source_weights.npz")
    md=np.load("/work/channel_directions.npz")
    mu={k:md[f"m{k}"] for k in range(1,7)}
    metric=spatial_design()
    source={}
    projected={}
    dc={}
    coords={1:((64,64),2,1),2:((32,32),2,1),3:((16,16),1,2),
            4:((8,8),1,1),5:((8,8),1,1),6:((8,8),1,1)}
    for k in range(1,7):
        w=expand_group(z[f"conv{k}_w"],4 if k==4 else 1)
        if k==4:w[np.arange(96),np.arange(96),1,1]+=1
        source[k]=w.reshape(*w.shape[:2],-1)
        projected[k]=source[k]@metric[k-1][0].T
        dc[k]=actual_dc(w,*coords[k])
    # This direction is a least-squares relation between the first bias and weights.
    mu[0]=np.linalg.lstsq(dc[1],-z["conv1_b"],rcond=None)[0]
    if fitted_stem:
        sm=np.load("/work/stem_projection.npz")
        projected[1]=(source[1].reshape(32,-1)@sm["P"].T).reshape(32,3,9)
    C={0:.2*np.eye(3)+.8*np.ones((3,3))}
    F={}
    norms={}
    for k in range(1,7):
        if k==1 and fitted_stem:
            F[k]=source[k].reshape(32,-1)@root(sm["Gss"])
        else:
            F[k]=whiten(source[k],C[k-1],metric[k-1][2])
        norms[k]=np.linalg.norm(F[k],axis=1)
        V=F[k]/np.maximum(norms[k][:,None],1e-12)
        corr=V@V.T
        if schur_metric:
            t=.9 if k==4 else .733
            channel_gram=.9*(t*corr+(1-t)*corr*corr)+.1*np.eye(len(mu[k]))
        else:
            channel_gram=channel_mix*corr+(1-channel_mix)*np.eye(len(mu[k]))
        C[k]=mu[k][:,None]*mu[k][None,:]*channel_gram
    # Squared coefficient-path importance, not gradients on examples.
    importance={}
    importance[6]=(z["fc2_w"]**2).sum(0)@(z["fc1_w"]**2)
    importance[6]/=np.mean(importance[6])
    for k in range(5,0,-1):
        w=source[k+1]
        importance[k]=np.einsum("oik,o->i",w*w,importance[k+1])
        importance[k]/=np.mean(importance[k])
    widths=[3,16,32,48,96,96,128]
    prev_sel=np.arange(3)
    Rprev=np.eye(3)
    answer={}
    report={f"C{k}":v for k,v in C.items()}
    for k in range(1,7):
        Psp,Q,G=metric[k-1]
        # Use projected source geometry for selection: the target cannot retain
        # coefficient directions removed by spatial support reduction.
        if k==1 and fitted_stem:
            Fselect=projected[k].reshape(32,-1)@root(sm["Gtt"])
        else:
            Fselect=whiten(projected[k],C[k-1],Q)
        sel,R,error=embedding(Fselect,importance[k]*mu[k]**2,mu[k],
                              widths[k],groups=4 if k==3 else 1)
        Cs=C[k-1][np.ix_(prev_sel,prev_sel)]
        A=np.einsum("oik,ij->ojk",projected[k],Rprev,optimize=True)
        if k==1:
            approx=A[sel].copy()
            separable_error=0.
        else:
            PP,DD,separable_error=depthwise(A,Cs,Q,importance[k])
            approx=PP[sel,:,None]*DD[None,:,:]
        if k==1 and fitted_stem:
            an=np.linalg.norm(approx.reshape(16,-1)@root(sm["Gtt"]),axis=1)
        else:
            an=np.linalg.norm(whiten(approx,Cs,Q),axis=1)
        ratio=norms[k][sel]/np.maximum(an,1e-10)
        gain=np.clip(ratio,.65,gain_cap)**restore_power
        if k==3:gain*=pool_gain
        approx*=gain[:,None,None]
        delta=z[f"conv{k}_b"]+dc[k]@mu[k-1]
        if k==3:delta=delta*pool_gain
        if k==1:
            # Target stem operates on the 32x32 averaged image.
            Ws=approx.reshape(16,3,3,3)
            As=actual_dc(Ws,(32,32),1,1)
            bs=delta[sel]-As@mu[0]
            answer["stem_w"]=Ws
            answer["stem_b"]=bs
        else:
            PP=PP[sel]*gain[:,None]
            dw=DD.reshape(widths[k-1],1,3,3)
            pw=PP.reshape(widths[k],widths[k-1],1,1)
            hw={2:(32,32),3:(16,16),4:(16,16),5:(8,8),6:(8,8)}[k]
            stride={2:2,3:1,4:2,5:1,6:2}[k]
            As=actual_dc(approx.reshape(widths[k],widths[k-1],3,3),hw,stride,1)
            bs=delta[sel]-As@mu[k-1][prev_sel]
            answer[f"dw{k-1}_w"]=dw
            answer[f"dw{k-1}_b"]=np.zeros(widths[k-1])
            answer[f"pw{k-1}_w"]=pw
            answer[f"pw{k-1}_b"]=bs
        report[f"sel{k}"]=sel
        report[f"R{k}"]=R
        report[f"gain{k}"]=gain
        report[f"ratio{k}"]=ratio
        report[f"source_norm{k}"]=norms[k]
        if verbose:
            print(k,"selection tensor error",round(error,4),
                  "separable tensor error",round(separable_error,4),
                  "gain range",np.round([gain.min(),np.median(gain),gain.max()],3),
                  "bias range",np.round([bs.min(),np.median(bs),bs.max()],3))
        prev_sel,Rprev=sel,R
    A,B=z["fc1_w"],z["fc2_w"]
    if head=="plain":
        slope=np.full(128,.5)
        correction=np.zeros(128)
    elif head=="soft":
        # Fixed algebraic row rule on tensors and weight-derived directions.
        # There is no ReLU evaluation, example generation, or behavior fitting.
        signed=A@mu[6]+z["fc1_b"]
        row_energy=2.141592653589793*np.einsum("oi,ij,oj->o",A,C[6],A)
        slope=.5*(1+signed/np.sqrt(signed*signed+1.570796326794897*row_energy+1e-20))
        correction=.398942280401433*row_energy/np.sqrt(signed*signed+row_energy+1e-20)
    else:raise ValueError(head)
    H=B@(slope[:,None]*A)
    hb=B@(slope*z["fc1_b"]+correction)+z["fc2_b"]
    # First-order attention contraction: covariance-shaped weight direction.
    attention_direction=attention_scale*2.141592653589793*C[6]@z["attn_q"]
    answer["fc_w"]=H
    answer["fc_b"]=hb+H@attention_direction
    assert sum(v.size for v in answer.values())==33436
    assert all(np.isfinite(v).all() for v in answer.values())
    np.savez(outpath,**{k:np.asarray(v,dtype=np.float64) for k,v in answer.items()})
    np.savez(outpath.replace(".npz","_design.npz"),**report,mu0=mu[0],
             head_slope=slope,head_correction=correction,attention_direction=attention_direction)
    if verbose:
        print("RGB coefficient direction",mu[0])
        print("head slope range",np.quantile(slope,[0,.25,.5,.75,1]))
        print("attention direction norm",np.linalg.norm(attention_direction))
        print("fc bias",np.round(answer["fc_b"],3))
        print("Saved",outpath)
    return answer
