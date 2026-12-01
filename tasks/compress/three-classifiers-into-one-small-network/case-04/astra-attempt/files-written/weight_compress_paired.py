
import numpy as np
from scipy.optimize import lsq_linear, nnls
from scipy.linalg import block_diag

def coords(h,w,dy=1,dx=1):
    return np.array([(dy*(i-h//2),dx*(j-w//2)) for i in range(h) for j in range(w)],float)

def spatial_metric(p,q=None,length=2.):
    if q is None:q=p
    return (1+((p[:,None]-q[None,:])**2).sum(-1)/length**2)**-.5

def project_spatial(w,oldcoords,newshape,length=1.5,ridge=.02):
    # A fixed coefficient-space projection, constrained to preserve kernel sums.
    p=coords(*newshape)
    G=spatial_metric(p,length=length)
    H=spatial_metric(p,oldcoords,length=length)
    G+=ridge*np.eye(len(p))
    R=np.linalg.solve(G,H)
    one=np.linalg.solve(G,np.ones(len(p)))
    R+=one[:,None]*(1-R.sum(0))[None,:]/one.sum()
    return np.einsum("ois,ts->oit",w.reshape(*w.shape[:2],-1),R).reshape(*w.shape[:2],*newshape)

def expand_group(w,groups=4):
    o,i,h,v=w.shape
    z=np.zeros((o,i*groups,h,v))
    for g in range(groups):
        z[g*(o//groups):(g+1)*(o//groups),g*i:(g+1)*i]=w[g*(o//groups):(g+1)*(o//groups)]
    return z

def boundary_sum(w,size,dilation=1):
    p=coords(*w.shape[-2:],dy=dilation,dx=dilation)
    a=np.maximum(0,1-np.abs(p[:,0])/size)*np.maximum(0,1-np.abs(p[:,1])/size)
    return np.einsum("ois,s->oi",w.reshape(*w.shape[:2],-1),a)

def centers(A,j,penalty=.04):
    out={}
    for k in range(2,7):
        w=A[f"m{j}_conv{k}_w"]
        if k==4:w=expand_group(w)
        K=boundary_sum(w,{2:32,3:16,4:8,5:8,6:8}[k],2 if k==3 else 1)
        b=A[f"m{j}_conv{k}_b"]
        p=.8 if k in [4,5] else .4
        lam=penalty*np.mean(np.sum(K*K,axis=0))
        B=np.r_[K,np.sqrt(lam)*np.eye(K.shape[1])]
        rhs=np.r_[-b,np.full(K.shape[1],np.sqrt(lam)*p)]
        out[k-1]=lsq_linear(B,rhs,bounds=(.03,2.),tol=1e-10).x
    out[6]=np.full(128,.35)
    return out

def coefficient_metric(w,cin,length):
    h,v=w.shape[-2:]
    return np.kron(cin,spatial_metric(coords(h,v),length=length))

def metric_factor(C):
    d,u=np.linalg.eigh((C+C.T)/2)
    return (u*np.sqrt(np.maximum(d,1e-9)))@u.T

def factor_rows(w,b,t,k,cin,length,importance=None,seed=0,restarts=12,terms=2,input_center=None):
    n,ic,h,v=w.shape
    centered_b=b.copy()
    if input_center is not None:
        centered_b+=boundary_sum(w,32 if h==3 and ic==16 else 16)@input_center
    raw=np.c_[w.reshape(n,-1),centered_b]
    C=coefficient_metric(w,cin,length)
    # Bias is a coefficient in the tensor factorization, not an evaluated output.
    C=block_diag(C,[[.25]])
    L=metric_factor(C)
    V=raw@L
    norm=np.linalg.norm(V,axis=1)
    U=V/np.maximum(norm[:,None],1e-12)
    R=raw/np.maximum(norm[:,None],1e-12)
    if importance is None:importance=np.ones(n)
    weights=np.maximum(importance*norm,1e-8)**2
    weights/=weights.mean()
    best=None
    rng=np.random.default_rng(seed)
    for rep in range(restarts):
        chosen=[int(rng.choice(n,p=weights/weights.sum()))]
        dist=np.maximum(0,1-U@U[chosen[0]])
        while len(chosen)<k:
            probs=weights*dist**2
            probs[chosen]=0
            if probs.sum()<1e-15:
                remaining=np.setdiff1d(np.arange(n),chosen)
                nxt=int(rng.choice(remaining))
            else:nxt=int(rng.choice(n,p=probs/probs.sum()))
            chosen.append(nxt)
            dist=np.minimum(dist,np.maximum(0,1-U@U[nxt]))
        P=U[chosen].copy()
        old=None
        for iteration in range(150):
            match=U@P.T
            lab=match.argmax(1)
            if old is not None and np.array_equal(lab,old):break
            old=lab.copy()
            for c in range(k):
                mask=lab==c
                if mask.any():
                    p=np.sum(weights[mask,None]*U[mask],axis=0)
                    P[c]=p/np.linalg.norm(p)
                else:
                    err=weights*np.maximum(0,1-match.max(1))**2
                    idx=int(np.argmax(err))
                    P[c]=U[idx]
        loss=np.sum(weights*(1-np.maximum(U@P.T,0).max(1)**2))
        if best is None or loss<best[0]:best=(loss,lab.copy())
    loss,lab=best
    prot=np.zeros((k,raw.shape[1]))
    tp=np.zeros(k)
    for c in range(k):
        mask=lab==c
        if not mask.any():
            idx=int(np.argmax(weights))
            mask=np.arange(n)==idx
        p=np.average(R[mask],axis=0,weights=weights[mask])
        scale=np.linalg.norm(p@L)
        prot[c]=p/scale
        tp[c]=np.average(t[mask]/norm[mask],weights=weights[mask])
    Q=prot@L
    cosine=U@Q.T
    M=np.zeros((n,k))
    for i in range(n):
        candidates=np.argsort(cosine[i])[-min(terms,k):]
        coeff,_=nnls(Q[candidates].T,V[i])
        M[i,candidates]=coeff
    resid=(raw-M@prot)@L
    err=np.sqrt(np.sum(importance[:,None]**2*resid**2)/
                np.sum(importance[:,None]**2*V**2))
    # Coefficient Gram matrix for the following tensor's channel metric.
    gram=Q@Q.T
    gram/=np.sqrt(np.diag(gram)[:,None]*np.diag(gram)[None,:])
    gram=.35*np.eye(k)+.50*gram+.15*gram**2
    cout=2.*gram*tp[:,None]*tp[None,:]
    diag={"relative_error":float(err),"cosine_quantiles":np.quantile(cosine.max(1),[0,.1,.25,.5,.75,1]),
          "prototype_centers":np.quantile(tp,[0,.25,.5,.75,1]),
          "terms":terms}
    pw=prot[:,:-1].reshape(k,ic,h,v)
    pb=prot[:,-1].copy()
    if input_center is not None:
        pb-=boundary_sum(pw,32 if h==3 and ic==16 else 16)@input_center
    return pw,pb,tp,M,cout,diag

def linear_importance(A,j):
    K4=expand_group(A[f"m{j}_conv4_w"]).sum((2,3))+np.eye(96)
    K5=A[f"m{j}_conv5_w"].sum((2,3))
    K6=A[f"m{j}_conv6_w"].sum((2,3))
    F2=A[f"m{j}_fc2_w"].copy()
    F2-=F2.mean(0,keepdims=True)
    H=F2@A[f"m{j}_fc1_w"]@K6@K5@K4
    imp={}
    for k in [3,2,1]:
        z=np.linalg.norm(H,axis=0)
        # Mix direct class-path importance with a floor to retain diverse filters.
        imp[k]=np.sqrt(.5+.5*(z/np.maximum(np.sqrt(np.mean(z*z)),1e-12))**2)
        if k>1:H=H@A[f"m{j}_conv{k}_w"].sum((2,3))
    return imp

def early_layers(A,members,terms=2,seed=0):
    cen={j:centers(A,j) for j in members}
    imp={j:linear_importance(A,j) for j in members}
    out={}
    maps={}
    shared={}
    cin=.8*np.ones((3,3))+.2*np.eye(3)
    prev_t=None
    for k,nout in [(1,16),(2,32),(3,48)]:
        Ws=[];Bs=[];Ts=[];Is=[]
        lengths={1:4.,2:1.5,3:1.}
        for j in members:
            w=A[f"m{j}_conv{k}_w"].copy()
            b=A[f"m{j}_conv{k}_b"].copy()
            if k==1:
                w=np.pad(w,((0,0),(0,0),(1,1),(0,0)))
            else:
                old_offset=boundary_sum(w,32 if k==2 else 16,1 if k==2 else 2)@cen[j][k-1]
                w=np.einsum("oihw,ir->orhw",w,maps[j,k-1])
                old=coords(*w.shape[-2:],dy=1 if k==2 else 2,dx=1 if k==2 else 2)
                w=project_spatial(w,old,(3,3),length=lengths[k])
                b+=old_offset-boundary_sum(w,32 if k==2 else 16)@prev_t
            Ws.append(w);Bs.append(b);Ts.append(cen[j][k]);Is.append(imp[j][k])
        w,b,tp,M,cout,diag=factor_rows(np.concatenate(Ws),np.concatenate(Bs),np.concatenate(Ts),
                                     nout,cin,lengths[k],np.concatenate(Is),seed+k,terms=terms,input_center=prev_t)
        for pos,j in enumerate(members):
            n=Ws[pos].shape[0]
            maps[j,k]=M[pos*n:(pos+1)*n]
        out[f"c{k}_w"]=w
        out[f"c{k}_b"]=b
        shared[k]=tp
        prev_t=tp
        cin=cout
        print("members",members,"layer",k,diag,flush=True)
    return out,maps,shared,cen,cin


def projective_factor(w,b,k,cin,importance,seed=53,terms=1,restarts=20,input_center=None,length=1.):
    n,ic,h,v=w.shape
    centered_b=b.copy()
    if input_center is not None:
        centered_b+=boundary_sum(w,8)@input_center
    raw=np.c_[w.reshape(n,-1),centered_b]
    C=block_diag(coefficient_metric(w,cin,length),[[.25]])
    L=metric_factor(C)
    V=raw@L
    norm=np.linalg.norm(V,axis=1)
    U=V/np.maximum(norm[:,None],1e-12)
    R=raw/np.maximum(norm[:,None],1e-12)
    weight=np.maximum(importance*norm,1e-10)**2
    weight/=weight.mean()
    rng=np.random.default_rng(seed)
    best=None
    for rep in range(restarts):
        chosen=[int(rng.choice(n,p=weight/weight.sum()))]
        dist=np.maximum(0,1-np.abs(U@U[chosen[0]]))
        while len(chosen)<k:
            probs=weight*dist**2
            probs[chosen]=0
            if probs.sum()<1e-15:
                nxt=int(rng.choice(np.setdiff1d(np.arange(n),chosen)))
            else:nxt=int(rng.choice(n,p=probs/probs.sum()))
            chosen.append(nxt)
            dist=np.minimum(dist,np.maximum(0,1-np.abs(U@U[nxt])))
        P=U[chosen].copy()
        last=None
        for it in range(100):
            dot=U@P.T
            lab=np.abs(dot).argmax(1)
            sign=np.sign(dot[np.arange(n),lab])
            state=lab*2+(sign>0)
            if last is not None and np.array_equal(last,state):break
            last=state
            for c in range(k):
                mask=lab==c
                if mask.any():
                    p=np.sum((weight[mask]*sign[mask])[:,None]*U[mask],axis=0)
                    P[c]=p/np.linalg.norm(p)
                else:
                    idx=int(np.argmax(weight*(1-np.abs(dot).max(1))**2))
                    P[c]=U[idx]
        dot=U@P.T
        score=np.sum(weight*(1-np.max(dot**2,axis=1)))
        if best is None or score<best[0]:best=(score,P.copy())
    _,P=best
    dot=U@P.T
    lab=np.abs(dot).argmax(1)
    sign=np.sign(dot[np.arange(n),lab])
    prot=np.zeros((k,raw.shape[1]))
    for c in range(k):
        mask=lab==c
        if not mask.any():
            idx=int(np.argmax(weight))
            mask=np.arange(n)==idx
        p=np.average(sign[mask,None]*R[mask],axis=0,weights=weight[mask])
        prot[c]=p/np.linalg.norm(p@L)
    Q=prot@L
    cosine=U@Q.T
    M=np.zeros((n,k))
    for i in range(n):
        ids=np.argsort(np.abs(cosine[i]))[-min(terms,k):]
        signs=np.sign(cosine[i,ids])
        coeff,_=nnls((Q[ids]*signs[:,None]).T,V[i])
        M[i,ids]=coeff*signs
    residual=(raw-M@prot)@L
    err=np.sqrt(np.sum(importance[:,None]**2*residual**2)/
                np.sum(importance[:,None]**2*V**2))
    print("projective tail error",err,"abs cosine",np.quantile(np.abs(cosine).max(1),[0,.1,.25,.5,.75,1]),flush=True)
    pw=prot[:,:-1].reshape(k,ic,h,v)
    pb=prot[:,-1].copy()
    if input_center is not None:
        pb-=boundary_sum(pw,8)@input_center
    return pw,pb,M

def shrink_pooled_kernel(w,newshape=(3,3)):
    # Linear coefficient resampling; preserves the finite-grid, pooled DC coefficient.
    oh,ow=w.shape[-2:]
    p=coords(oh,ow)
    q=coords(*newshape)
    pos=p/np.array([max(oh//2,1),max(ow//2,1)])
    R=np.maximum(0,1-np.abs(pos[:,None,0]-q[None,:,0]))*np.maximum(0,1-np.abs(pos[:,None,1]-q[None,:,1]))
    R/=np.maximum(R.sum(1,keepdims=True),1e-12)
    oldatt=np.prod(1-np.abs(p)/8,axis=1)
    newatt=np.prod(1-np.abs(q)/8,axis=1)
    R*=oldatt[:,None]/newatt[None,:]
    return np.einsum("ois,st->oit",w.reshape(*w.shape[:2],-1),R).reshape(*w.shape[:2],*newshape)

def fused_tail(A,j,M3,t3,gate_res=.75):
    # Fold removed rectifiers with fixed slopes .75 (residual), .5, .5.
    # Compute a translation-averaged finite-grid kernel by summing weight-product paths.
    R=expand_group(A[f"m{j}_conv4_w"]).copy()
    R[:,:,1,1]+=np.eye(96)
    R=np.einsum("oihw,ir->orhw",R,M3)
    W5=A[f"m{j}_conv5_w"]
    W6=A[f"m{j}_conv6_w"]
    F1=A[f"m{j}_fc1_w"]
    result=np.zeros((128,M3.shape[1],9,9))
    for iy in range(7):
        dy=iy-3
        left=F1@W6[:,:,iy,0]
        for ix in range(7):
            dx=ix-3
            middle=left@W5[:,:,0,ix]
            for ry in range(3):
                y=dy+ry-1
                ay=(8-(max(0,dy,y)-min(0,dy,y)))/(8-abs(y))
                for rx in range(3):
                    x=dx+rx-1
                    ax=(8-(max(0,dx,x)-min(0,dx,x)))/(8-abs(x))
                    result[:,:,y+4,x+4]+=ay*ax*(middle@R[:,:,ry,rx])
    result*=gate_res*.5*.5
    result=shrink_pooled_kernel(result)
    # Last-layer centering direction is derived from conv6 row norms.
    norm=np.linalg.norm(W6.reshape(128,-1),axis=1)
    t6=.35*norm/np.sqrt(np.mean(norm**2))
    bias=F1@t6+A[f"m{j}_fc1_b"]-boundary_sum(result,8)@t3
    head=A[f"m{j}_fc2_w"].copy()
    head-=head.mean(0,keepdims=True)
    hb=A[f"m{j}_fc2_b"].copy()
    hb-=hb.mean()
    return result,bias,head,hb

def finish_candidate(A,E,tag,seed=53):
    members=E["members"].astype(int).tolist()
    tails=[];biases=[];heads=[];hbs=[]
    for j in members:
        w,b,h,hb=fused_tail(A,j,E[f"map_{j}_3"],E["shared_3"])
        tails.append(w);biases.append(b);heads.append(h/len(members));hbs.append(hb/len(members))
    for ai in range(len(members)):
        for bi in range(ai+1,len(members)):
            ta=np.einsum("co,oihw->cihw",heads[ai],tails[ai])
            tb=np.einsum("co,oihw->cihw",heads[bi],tails[bi])
            cs=np.sum(ta*tb,axis=(1,2,3))/np.sqrt(np.sum(ta*ta,axis=(1,2,3))*np.sum(tb*tb,axis=(1,2,3)))
            print("tail class tensor cosines",members[ai],members[bi],np.round(cs,3),flush=True)
    w=np.concatenate(tails)
    b=np.concatenate(biases)
    h=np.concatenate(heads,axis=1)
    hb=np.sum(hbs,axis=0)
    importance=np.linalg.norm(h,axis=0)
    pw,pb,M=projective_factor(w,b,46,E["cin"],importance,seed=seed,terms=1,input_center=E["shared_3"])
    # |M| merges absolute-value terms; the remaining linear term is retained exactly.
    B=h@np.abs(M)
    linear=.5*(h@w.reshape(len(w),-1)-B@pw.reshape(46,-1))
    fb=hb+.5*(h@b-B@pb)
    u,s,vt=np.linalg.svd(linear,full_matrices=False)
    lv=vt[:9]*np.sqrt(s[:9,None])
    lu=u[:,:9]*np.sqrt(s[:9])[None,:]
    out={k:E[k].copy() for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
    out["c4_w"]=np.concatenate([pw,lv.reshape(9,48,3,3),-lv.reshape(9,48,3,3)])
    out["c4_b"]=np.r_[pb,np.zeros(18)]
    out["fc_w"]=np.c_[B,lu,-lu]
    out["fc_b"]=fb
    out={k:np.asarray(v,dtype=np.float64) for k,v in out.items()}
    np.savez(f"/work/candidate_{tag}.npz",**out)
    # Weight-only validation of the correction identity.
    approx=.5*(out["fc_w"]@out["c4_w"].reshape(64,-1))
    exact=.5*h@w.reshape(len(w),-1)
    print(tag,"linear correction relative residual",np.linalg.norm(approx-exact)/np.linalg.norm(exact),
          "c4 norm",np.linalg.norm(out["c4_w"]),"fc norm",np.linalg.norm(out["fc_w"]),
          "bias range",out["fc_b"].min(),out["fc_b"].max(),flush=True)
    np.savez(f"/work/tail_{tag}.npz",w=w,b=b,h=h,hb=hb,M=M)
    return out


def paired_rows(w,b,t,nout,cin,length,importance,input_center=None,size=32,seed=73):
    n,ic,h,v=w.shape
    bc=b.copy()
    if input_center is not None:bc+=boundary_sum(w,size)@input_center
    k=nout//2
    pw,pc,Ms=projective_factor(w,bc,k,cin,importance,seed=seed,terms=1,
                             input_center=None,length=length,restarts=30)
    raw=np.c_[w.reshape(n,-1),bc]
    proto=np.c_[pw.reshape(k,-1),pc]
    C=block_diag(coefficient_metric(w,cin,length),[[.25]])
    L=metric_factor(C)
    V=raw@L
    Q=proto@L
    gram=Q@Q.T
    linear=V@Q.T@np.linalg.inv(gram+1e-5*np.eye(k))
    absolute=np.abs(Ms)
    M=np.c_[.5*(linear+absolute),.5*(absolute-linear)]
    norm=np.linalg.norm(V,axis=1)
    dot=V@Q.T/np.maximum(norm[:,None],1e-12)
    lab=np.abs(dot).argmax(1)
    weights=(importance*norm)**2
    tab=np.zeros(k)
    for c in range(k):
        mask=lab==c
        if not mask.any():mask=np.ones(n,dtype=bool)
        tab[c]=np.average((t[mask]-.5*bc[mask])/np.maximum(norm[mask],1e-12),
                          weights=weights[mask])
    tab=np.maximum(tab,.5*np.abs(pc)+.02)
    tp=np.r_[tab+.5*pc,tab-.5*pc]
    pb=pc.copy()
    if input_center is not None:pb-=boundary_sum(pw,size)@input_center
    outw=np.r_[pw,-pw]
    outb=np.r_[pb,-pb]
    fullgram=np.block([[gram,-gram],[-gram,gram]])
    fullgram/=np.sqrt(np.diag(fullgram)[:,None]*np.diag(fullgram)[None,:])
    cout=2*(.35*np.eye(nout)+.5*fullgram+.15*fullgram**2)*tp[:,None]*tp[None,:]
    resid=(raw-linear@proto)@L
    err=np.sqrt(np.sum(importance[:,None]**2*resid**2)/np.sum(importance[:,None]**2*V**2))
    print("paired linear tensor error",err,"center range",tp.min(),tp.max(),flush=True)
    return outw,outb,tp,M,cout

def early_paired(A,members,paired=(1,2),seed=73):
    cen={j:centers(A,j) for j in members}
    imp={j:linear_importance(A,j) for j in members}
    out={};maps={};shared={}
    cin=.8*np.ones((3,3))+.2*np.eye(3)
    prev_t=None
    for k,nout in [(1,16),(2,32),(3,48)]:
        Ws=[];Bs=[];Ts=[];Is=[]
        lengths={1:4.,2:1.5,3:1.}
        for j in members:
            w=A[f"m{j}_conv{k}_w"].copy()
            b=A[f"m{j}_conv{k}_b"].copy()
            if k==1:w=np.pad(w,((0,0),(0,0),(1,1),(0,0)))
            else:
                size=32 if k==2 else 16
                old_offset=boundary_sum(w,size,1 if k==2 else 2)@cen[j][k-1]
                w=np.einsum("oihw,ir->orhw",w,maps[j,k-1])
                old=coords(*w.shape[-2:],dy=1 if k==2 else 2,dx=1 if k==2 else 2)
                w=project_spatial(w,old,(3,3),length=lengths[k])
                b+=old_offset-boundary_sum(w,size)@prev_t
            Ws.append(w);Bs.append(b);Ts.append(cen[j][k]);Is.append(imp[j][k])
        args=[np.concatenate(Ws),np.concatenate(Bs),np.concatenate(Ts),nout,cin,lengths[k],np.concatenate(Is)]
        if k in paired:
            w,b,tp,M,cout=paired_rows(*args,input_center=prev_t,size=32 if k<3 else 16,seed=seed+k)
        else:
            w,b,tp,M,cout,diag=factor_rows(*args,seed=seed+k,terms=2,input_center=prev_t)
            print("unpaired layer",k,diag,flush=True)
        for pos,j in enumerate(members):
            n=Ws[pos].shape[0]
            maps[j,k]=M[pos*n:(pos+1)*n]
        out[f"c{k}_w"]=w;out[f"c{k}_b"]=b
        shared[k]=tp
        prev_t=tp;cin=cout
    return out,maps,shared,cen,cin


def expanded_tail(A,j,E,strength=.35):
    M3=E[f"map_{j}_3"]
    shared=E["shared_3"]
    C={k:E[f"center_{j}_{k}"] for k in range(1,7)}
    R0=expand_group(A[f"m{j}_conv4_w"]).copy()
    R0[:,:,1,1]+=np.eye(96)
    R=np.einsum("oihw,ir->orhw",R0,M3)
    W5=A[f"m{j}_conv5_w"]
    W6=A[f"m{j}_conv6_w"]
    F1=A[f"m{j}_fc1_w"]
    F2=A[f"m{j}_fc2_w"].copy()
    F2-=F2.mean(0,keepdims=True)
    fb=A[f"m{j}_fc2_b"].copy()
    fb-=fb.mean()
    z5=np.zeros((128,M3.shape[1],3,9))
    z6=np.zeros((128,M3.shape[1],9,9))
    for ix in range(7):
        dx=ix-3
        for ry in range(3):
            for rx in range(3):
                x=dx+rx-1
                ax=(8-(max(0,dx,x)-min(0,dx,x)))/(8-abs(x))
                z5[:,:,ry,x+4]+=ax*(W5[:,:,0,ix]@R[:,:,ry,rx])
    for iy in range(7):
        dy=iy-3
        for ix in range(7):
            dx=ix-3
            middle=W6[:,:,iy,0]@W5[:,:,0,ix]
            for ry in range(3):
                y=dy+ry-1
                ay=(8-(max(0,dy,y)-min(0,dy,y)))/(8-abs(y))
                for rx in range(3):
                    x=dx+rx-1
                    ax=(8-(max(0,dx,x)-min(0,dx,x)))/(8-abs(x))
                    z6[:,:,y+4,x+4]+=ay*ax*(middle@R[:,:,ry,rx])
    z5=shrink_pooled_kernel(.75*z5)
    z6=shrink_pooled_kernel(.75*.5*z6)
    zh=.5*np.einsum("oi,irhw->orhw",F1,z6)
    norm=np.linalg.norm(W6.reshape(128,-1),axis=1)
    C[6]=.35*norm/np.sqrt(np.mean(norm**2))
    zc4=boundary_sum(R0,8)@C[3]+A[f"m{j}_conv4_b"]
    zc5=boundary_sum(W5,8)@C[4]+A[f"m{j}_conv5_b"]
    zc6=boundary_sum(W6,8)@C[5]+A[f"m{j}_conv6_b"]
    zch=F1@C[6]+A[f"m{j}_fc1_b"]
    kernels=[R,z5,z6,zh]
    bias=[c-boundary_sum(w,8)@shared for w,c in zip(kernels,[zc4,zc5,zc6,zch])]
    B6=.5*F2@F1
    B5=.5*B6@boundary_sum(W6,8)
    B4=.5*B5@boundary_sum(W5,8)
    Bs=[strength*B4,strength*B5,strength*B6,F2]
    # Subtract the affine parts already included in the retained head term.
    linear=np.zeros((10,M3.shape[1],3,3))
    base=fb.copy()
    for w,B,d,t in zip(kernels[:3],Bs[:3],[.75,.5,.5],[C[4],C[5],C[6]]):
        linear-=d*np.einsum("co,oihw->cihw",B,w)
        base-=B@t
    base-=boundary_sum(linear,8)@shared
    return np.concatenate(kernels),np.concatenate(bias),np.concatenate(Bs,axis=1),linear,base

def finish_expanded(A,E,tag,strength=.35,seed=83):
    members=E["members"].astype(int).tolist()
    tails=[];biases=[];heads=[];linears=[];bases=[]
    for j in members:
        w,b,h,lin,base=expanded_tail(A,j,E,strength)
        tails.append(w);biases.append(b);heads.append(h/len(members))
        linears.append(lin/len(members));bases.append(base/len(members))
    w=np.concatenate(tails);b=np.concatenate(biases);h=np.concatenate(heads,axis=1)
    lin=np.sum(linears,axis=0).reshape(10,-1)
    base=np.sum(bases,axis=0)
    pw,pb,M=projective_factor(w,b,46,E["cin"],np.linalg.norm(h,axis=0),seed=seed,terms=1,
                             input_center=E["shared_3"],restarts=24)
    B=h@np.abs(M)
    correction=lin+.5*(h@w.reshape(len(w),-1)-B@pw.reshape(46,-1))
    fb=base+.5*(h@b-B@pb)
    u,s,vt=np.linalg.svd(correction,full_matrices=False)
    lv=vt[:9]*np.sqrt(s[:9,None])
    lu=u[:,:9]*np.sqrt(s[:9])[None,:]
    out={k:E[k].copy() for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
    out["c4_w"]=np.r_[pw,lv.reshape(9,48,3,3),-lv.reshape(9,48,3,3)]
    out["c4_b"]=np.r_[pb,np.zeros(18)]
    out["fc_w"]=np.c_[B,lu,-lu]
    out["fc_b"]=fb
    out={k:np.asarray(v,dtype=np.float64) for k,v in out.items()}
    np.savez(f"/work/candidate_{tag}.npz",**out)
    original=lin+.5*h@w.reshape(len(w),-1)
    reduced=.5*out["fc_w"]@out["c4_w"].reshape(64,-1)
    print(tag,"linear identity relative residual",np.linalg.norm(original-reduced)/np.linalg.norm(original),
          "tensor maxima",{k:round(float(np.max(np.abs(v))),4) for k,v in out.items()},flush=True)
    np.savez(f"/work/tail_{tag}.npz",w=w,b=b,h=h,linear=lin,base=base,M=M)
    return out
