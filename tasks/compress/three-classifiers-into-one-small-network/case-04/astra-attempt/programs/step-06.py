# WHY: Implement algebraic late-layer fusion and signed weight-factor compression.
# Every optimization objective compares parameter tensors; no images, outputs, or activations are used.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code=r'''

def projective_factor(w,b,k,cin,importance,seed=53,terms=1,restarts=20):
    n,ic,h,v=w.shape
    raw=np.c_[w.reshape(n,-1),b]
    C=block_diag(coefficient_metric(w,cin,1.),[[.25]])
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
    return prot[:,:-1].reshape(k,ic,h,v),prot[:,-1],M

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
    pw,pb,M=projective_factor(w,b,46,E["cin"],importance,seed=seed,terms=1)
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
'''
with open("/work/weight_compress.py","a") as f:f.write(code)
print("Saved weight-product fusion and projective compression.")
