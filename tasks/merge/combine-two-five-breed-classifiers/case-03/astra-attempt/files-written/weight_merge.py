
import numpy as np
from scipy.linalg import block_diag

LAYERS=("c1","c2","c3")
def spatial_metric(h,w,length):
    p=np.array([(i,j) for i in range(h) for j in range(w)],float)
    d=np.linalg.norm(p[:,None]-p[None,:],axis=2)
    return np.exp(-d/length) if length>0 else np.eye(h*w)

def metric_matrix(ch,h,w,length):
    return block_diag(np.kron(ch,spatial_metric(h,w,length)),np.ones((1,1)))

def inner(x,y,M):
    return x@M@y.T

def cluster_filters(X, M, importance, k):
    norms=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",X,M,X),1e-20))
    U=X/norms[:,None]
    weights=importance*norms**2
    n=len(X)
    for inds in (np.arange(n//2),np.arange(n//2,n)):
        weights[inds]/=weights[inds].sum()
    # Weighted spherical agglomeration, followed by deterministic refinement.
    V=U*weights[:,None]
    members=[[i] for i in range(n)]
    while len(V)>k:
        gram=V@M@V.T
        lengths=np.sqrt(np.maximum(np.diag(gram),0))
        merged=np.sqrt(np.maximum(lengths[:,None]**2+lengths[None,:]**2+2*gram,0))
        cost=lengths[:,None]+lengths[None,:]-merged
        np.fill_diagonal(cost,np.inf)
        i,j=np.unravel_index(np.argmin(cost),cost.shape)
        if i>j: i,j=j,i
        V[i]+=V[j]
        members[i]+=members[j]
        V=np.delete(V,j,axis=0)
        members.pop(j)
    C=V/np.sqrt(np.einsum("ij,jk,ik->i",V,M,V))[:,None]
    ass=np.empty(n,int)
    for j,inds in enumerate(members): ass[inds]=j
    for it in range(50):
        sim=U@M@C.T
        new=sim.argmax(1)
        # Retain a representative for each otherwise-empty cluster.
        for j in range(k):
            if not np.any(new==j):
                eligible=np.flatnonzero(ass==j)
                new[eligible[np.argmax(sim[eligible,j])]]=j
        if np.array_equal(new,ass): break
        ass=new
        V=np.array([(weights[ass==j,None]*U[ass==j]).sum(0) for j in range(k)])
        C=V/np.sqrt(np.einsum("ij,jk,ik->i",V,M,V))[:,None]
    T=np.zeros((n,k)); T[np.arange(n),ass]=norms
    R=X-T@C
    err=np.einsum("ij,jk,ik->i",R,M,R)
    stats={"relative_error":float(np.sum(importance*err)/np.sum(importance*norms**2)),
           "cosine_quantiles":np.quantile((U@M@C.T)[np.arange(n),ass],[0,.25,.5,.75,1]).tolist(),
           "cluster_sizes":np.bincount(ass,minlength=k).tolist(),
           "source_relative_error":[float(np.sum(importance[a:b]*err[a:b])/
                 np.sum(importance[a:b]*norms[a:b]**2)) for a,b in ((0,n//2),(n//2,n))]}
    return C,T,stats

def source_info(S):
    active={}
    importance={}
    for s in "AB":
        active[s]=np.flatnonzero(np.linalg.norm(S[f"{s}_f1_W"],axis=1)>.9)
        head=S[f"{s}_f2_W"][:,active[s]]
        head=head-head.mean(0)
        downstream=(head*head).sum(0)
        fw=S[f"{s}_f1_W"][active[s]].reshape(len(active[s]),64,16)
        importance[s]={}
        importance[s]["c3"]=np.einsum("u,ucs->c",downstream,fw**2)
        for l,nextl in (("c2","c3"),("c1","c2")):
            importance[s][l]=np.einsum("o,oihw->i",importance[s][nextl],S[f"{s}_{nextl}_W"]**2)
    return active,importance

def build(S, lengths=(2.,1.5,.8), channel_identity=.25, rgb=.8):
    active,importance=source_info(S)
    out={}
    records=[]
    maps={}
    ch=(1-rgb)*np.eye(3)+rgb*np.ones((3,3))
    for li,(layer,k) in enumerate(zip(LAYERS,(16,32,64))):
        ws=[]
        for s in "AB":
            w=S[f"{s}_{layer}_W"].copy()
            if li: w=np.einsum("oihw,ij->ojhw",w,maps[s])
            ws.append(w)
        allw=np.concatenate(ws)
        allb=np.concatenate([S[f"{s}_{layer}_b"] for s in "AB"])
        X=np.column_stack([allw.reshape(len(allw),-1),allb])
        M=metric_matrix(ch,*allw.shape[2:],lengths[li])
        imp=np.concatenate([importance[s][layer] for s in "AB"])
        # Equal aggregate importance for the two source tasks.
        for inds in (slice(0,k),slice(k,2*k)):
            imp[inds]/=imp[inds].sum()
        C,T,stats=cluster_filters(X,M,imp,k)
        out[layer+"_W"]=C[:,:-1].reshape(k,*allw.shape[1:])
        out[layer+"_b"]=C[:,-1]
        maps={"A":T[:k],"B":T[k:]}
        G=np.clip(C@M@C.T,-1,1)
        # A PSD polynomial similarity of weight directions, not measured activations.
        P=.25+.5*G+.25*G*G
        ch=channel_identity*np.eye(k)+(1-channel_identity)*P
        records.append((layer,stats))
    fws=[]; fbs=[]
    out["f2_W"]=np.zeros((10,64)); out["f2_b"]=np.zeros(10)
    offset=0
    for si,s in enumerate("AB"):
        ids=active[s]
        fw=S[f"{s}_f1_W"][ids].reshape(len(ids),64,16)
        fws.append(np.einsum("uis,ij->ujs",fw,maps[s]).reshape(len(ids),1024))
        fbs.append(S[f"{s}_f1_b"][ids])
        h=S[f"{s}_f2_W"][:,ids].copy()
        b=S[f"{s}_f2_b"].copy()
        h-=h.mean(0); b-=b.mean()
        out["f2_W"][si*5:(si+1)*5,offset:offset+len(ids)]=h
        out["f2_b"][si*5:(si+1)*5]=b
        offset+=len(ids)
    assert offset==64
    out["f1_W"]=np.concatenate(fws); out["f1_b"]=np.concatenate(fbs)
    return out,records


def outgoing_gram(S,active,importance,layer):
    pieces=[]
    for s in "AB":
        if layer=="c3":
            ids=active[s]
            h=S[f"{s}_f2_W"][:,ids]
            h=h-h.mean(0)
            d=np.sqrt((h*h).sum(0))
            w=S[f"{s}_f1_W"][ids].reshape(len(ids),64,16)*d[:,None,None]
            o=w.transpose(1,0,2).reshape(64,-1)
        else:
            nxt={"c1":"c2","c2":"c3"}[layer]
            w=S[f"{s}_{nxt}_W"]*np.sqrt(importance[s][nxt])[:,None,None,None]
            o=w.transpose(1,0,2,3).reshape(w.shape[1],-1)
        pieces.append(o@o.T)
    return block_diag(*pieces)

def cluster_twosided(X,M,Gout,k,alpha=.7,balance=0.):
    import heapq
    norms=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",X,M,X),1e-20))
    U=X/norms[:,None]
    G=Gout*np.outer(norms,norms)
    n=len(U)
    for inds in (slice(0,n//2),slice(n//2,n)):
        G[inds,inds]/=np.diag(G)[inds].sum()
    G[:n//2,:n//2]*=np.exp(balance)
    G[n//2:,n//2:]*=np.exp(-balance)
    q=np.diag(G).copy()
    Gin=np.clip(U@M@U.T,-1,1)
    def summary(ids):
        ix=np.ix_(ids,ids)
        g=G[ix]; z=Gin[ix]
        a=alpha*q[ids]+(1-alpha)*g.sum(1)
        positive=np.maximum(a,0)
        norm=np.sqrt(max(positive@z@positive,1e-30))
        coeff=positive/norm
        const=alpha*q[ids].sum()+(1-alpha)*(g*z).sum()
        mass=alpha*q[ids].sum()+(1-alpha)*g.sum()
        cost=const+mass-2*a@z@coeff
        return float(max(cost,0)),coeff
    clusters={i:[i] for i in range(n)}
    costs={i:0. for i in range(n)}
    heap=[]
    def push(i,j):
        cost,_=summary(clusters[i]+clusters[j])
        heapq.heappush(heap,(cost-costs[i]-costs[j],i,j,cost))
    for i in range(n):
        for j in range(i): push(j,i)
    serial=n
    while len(clusters)>k:
        _,i,j,cost=heapq.heappop(heap)
        if i not in clusters or j not in clusters: continue
        ids=clusters.pop(i)+clusters.pop(j)
        costs.pop(i);costs.pop(j)
        clusters[serial]=ids;costs[serial]=cost
        for t in clusters:
            if t!=serial: push(t,serial)
        serial+=1
    groups=list(clusters.values())
    vals=[summary(g)[0] for g in groups]
    moves=0
    for sweep in range(20):
        changed=0
        for i in range(n):
            old=next(j for j,g in enumerate(groups) if i in g)
            if len(groups[old])==1: continue
            remainder=[t for t in groups[old] if t!=i]
            rvalue=summary(remainder)[0]
            best_delta=0.; best=None
            for j in range(k):
                if j==old: continue
                val=summary(groups[j]+[i])[0]
                delta=rvalue+val-vals[old]-vals[j]
                if delta<best_delta-1e-12:
                    best_delta=delta;best=(j,val)
            if best is not None:
                j,val=best
                groups[old]=remainder;groups[j].append(i)
                vals[old]=rvalue;vals[j]=val
                changed+=1
        moves+=changed
        if not changed: break
    C=[];T=np.zeros((n,k));ass=np.empty(n,int)
    for j,ids in enumerate(groups):
        _,coef=summary(ids)
        C.append(coef@U[ids])
        T[ids,j]=norms[ids];ass[ids]=j
    C=np.array(C)
    R=X-T@C
    err=np.einsum("ij,jk,ik->i",R,M,R)/norms**2
    stats={"two_sided_objective":float(sum(vals)),
           "geometric_error":float(q@err/q.sum()),
           "source_errors":[float(q[a:b]@err[a:b]/q[a:b].sum()) for a,b in ((0,n//2),(n//2,n))],
           "cosine_quantiles":np.quantile((U@M@C.T)[np.arange(n),ass],[0,.25,.5,.75,1]).tolist(),
           "cluster_sizes":[len(g) for g in groups],"refinement_moves":moves}
    return C,T,stats

def build_twosided(S,lengths=(2.,1.5,.8),channel_identity=.25,rgb=.8,alpha=.7):
    active,importance=source_info(S)
    out={};records=[];maps={};details={}
    ch=(1-rgb)*np.eye(3)+rgb*np.ones((3,3))
    for li,(layer,k) in enumerate(zip(LAYERS,(16,32,64))):
        ws=[]
        for s in "AB":
            w=S[f"{s}_{layer}_W"].copy()
            if li:w=np.einsum("oihw,ij->ojhw",w,maps[s])
            ws.append(w)
        allw=np.concatenate(ws)
        allb=np.concatenate([S[f"{s}_{layer}_b"] for s in "AB"])
        X=np.column_stack([allw.reshape(len(allw),-1),allb])
        M=metric_matrix(ch,*allw.shape[2:],lengths[li])
        Gout=outgoing_gram(S,active,importance,layer)
        C,T,stats=cluster_twosided(X,M,Gout,k,alpha)
        out[layer+"_W"]=C[:,:-1].reshape(k,*allw.shape[1:])
        out[layer+"_b"]=C[:,-1]
        maps={"A":T[:k],"B":T[k:]}
        G=np.clip(C@M@C.T,-1,1)
        P=.25+.5*G+.25*G*G
        ch=channel_identity*np.eye(k)+(1-channel_identity)*P
        records.append((layer,stats))
        for name,value in (("X",X),("M",M),("C",C),("T",T),("Gout",Gout)):
            details[layer+"_"+name]=value
    fws=[];fbs=[]
    out["f2_W"]=np.zeros((10,64));out["f2_b"]=np.zeros(10)
    offset=0
    for si,s in enumerate("AB"):
        ids=active[s]
        fw=S[f"{s}_f1_W"][ids].reshape(len(ids),64,16)
        fws.append(np.einsum("uis,ij->ujs",fw,maps[s]).reshape(len(ids),1024))
        fbs.append(S[f"{s}_f1_b"][ids])
        h=S[f"{s}_f2_W"][:,ids].copy();b=S[f"{s}_f2_b"].copy()
        h-=h.mean(0);b-=b.mean()
        out["f2_W"][si*5:(si+1)*5,offset:offset+len(ids)]=h
        out["f2_b"][si*5:(si+1)*5]=b
        offset+=len(ids)
    assert offset==64
    out["f1_W"]=np.concatenate(fws);out["f1_b"]=np.concatenate(fbs)
    return out,records,details


def normalized_problem(X,M,Gout):
    norms=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",X,M,X),1e-20))
    U=X/norms[:,None]
    G=Gout*np.outer(norms,norms)
    n=len(X)
    for ix in (slice(0,n//2),slice(n//2,n)):
        G[ix,ix]/=np.diag(G)[ix].sum()
    return norms,U,G

def simplex_projection(V,mass):
    mass=np.broadcast_to(np.asarray(mass), (len(V),))
    out=np.zeros_like(V)
    ids=np.flatnonzero(mass>1e-15)
    if not len(ids):return out
    sv=np.sort(V[ids],axis=1)[:,::-1]
    css=np.cumsum(sv,axis=1)-mass[ids,None]
    idx=np.arange(1,V.shape[1]+1)
    ok=sv-css/idx>0
    rho=ok.sum(1)-1
    theta=css[np.arange(len(ids)),rho]/(rho+1)
    out[ids]=np.maximum(V[ids]-theta[:,None],0)
    return out

def refine_map(X,M,Gout,C,T,cap=.15,alpha=.7,ridge=.05):
    norms,U,G=normalized_problem(X,M,Gout)
    q=np.diag(G)
    P0=T/norms[:,None]
    initial_residual=U-P0@C
    initial_distance=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",initial_residual,M,initial_residual),0))
    rowcap=np.minimum(cap,.5*initial_distance)
    rowcap[initial_distance<1e-8]=0.
    lower=(1-rowcap[:,None])*P0
    H=alpha*np.diag(q)+(1-alpha)*G
    Hbar=H/q[:,None]
    D=np.sqrt(q)
    Hsym=H/np.outer(D,D)
    K=C@M@C.T
    F=U@M@C.T
    lips=np.linalg.eigvalsh(Hsym)[-1]*np.linalg.eigvalsh(K)[-1]+ridge
    P=P0.copy();Y=P.copy();momentum=1.
    for it in range(600):
        grad=Hbar@(Y@K-F)+ridge*(Y-P0)
        new=lower+simplex_projection(Y-grad/lips-lower,rowcap)
        newmom=(1+np.sqrt(1+4*momentum**2))/2
        Y=new+(momentum-1)/newmom*(new-P)
        delta=np.max(np.abs(new-P))
        P=new;momentum=newmom
        if delta<1e-10 and it>50:break
    def errors(P):
        R=U-P@C
        RG=R@M@R.T
        vals=[]
        geo=[]
        n=len(U)
        for a,b in ((0,n//2),(n//2,n)):
            geo.append(float(q[a:b]@np.diag(RG)[a:b]))
            vals.append(float(alpha*geo[-1]+(1-alpha)*np.sum(G[a:b,a:b]*RG[a:b,a:b])))
        return vals,geo
    before,bgeo=errors(P0);after,ageo=errors(P)
    stats={"tensor_errors_before":before,"tensor_errors_after":after,
           "geometry_errors_before":bgeo,"geometry_errors_after":ageo,
           "off_primary_mass_quantiles":np.quantile(1-P[np.arange(len(P)),P0.argmax(1)],[0,.25,.5,.75,1]).tolist(),
           "iterations":it+1,"exact_matches_locked":int(np.count_nonzero(rowcap==0))}
    score=max(after)+.25*sum(after)
    return norms[:,None]*P,stats,score

def build_balanced(S,lengths=(2.,1.5,.8),channel_identity=.25,rgb=.8,alpha=.7,cap=.15):
    active,importance=source_info(S)
    out={};records=[];maps={};details={}
    ch=(1-rgb)*np.eye(3)+rgb*np.ones((3,3))
    for li,(layer,k) in enumerate(zip(LAYERS,(16,32,64))):
        ws=[]
        for s in "AB":
            w=S[f"{s}_{layer}_W"].copy()
            if li:w=np.einsum("oihw,ij->ojhw",w,maps[s])
            ws.append(w)
        allw=np.concatenate(ws)
        allb=np.concatenate([S[f"{s}_{layer}_b"] for s in "AB"])
        X=np.column_stack([allw.reshape(len(allw),-1),allb])
        M=metric_matrix(ch,*allw.shape[2:],lengths[li])
        Gout=outgoing_gram(S,active,importance,layer)
        options=[]
        for balance in (-.5,-.25,0.,.25,.5):
            C,T,cs=cluster_twosided(X,M,Gout,k,alpha,balance)
            T,rs,score=refine_map(X,M,Gout,C,T,cap,alpha)
            options.append((score,balance,C,T,cs,rs))
        best=min(options,key=lambda v:v[0])
        score,balance,C,T,cs,rs=best
        print(layer,"weight-only alternatives",[(round(o[1],2),round(o[0],6)) for o in options],flush=True)
        out[layer+"_W"]=C[:,:-1].reshape(k,*allw.shape[1:])
        out[layer+"_b"]=C[:,-1]
        maps={"A":T[:k],"B":T[k:]}
        G=np.clip(C@M@C.T,-1,1)
        P=.25+.5*G+.25*G*G
        ch=channel_identity*np.eye(k)+(1-channel_identity)*P
        records.append((layer,{"balance":balance,"score":score,"clusters":cs,"correction":rs}))
        for name,value in (("X",X),("M",M),("C",C),("T",T),("Gout",Gout)):
            details[layer+"_"+name]=value
    fws=[];fbs=[]
    out["f2_W"]=np.zeros((10,64));out["f2_b"]=np.zeros(10)
    offset=0
    for si,s in enumerate("AB"):
        ids=active[s]
        fw=S[f"{s}_f1_W"][ids].reshape(len(ids),64,16)
        fws.append(np.einsum("uis,ij->ujs",fw,maps[s]).reshape(len(ids),1024))
        fbs.append(S[f"{s}_f1_b"][ids])
        h=S[f"{s}_f2_W"][:,ids].copy();b=S[f"{s}_f2_b"].copy()
        h-=h.mean(0);b-=b.mean()
        out["f2_W"][si*5:(si+1)*5,offset:offset+len(ids)]=h
        out["f2_b"][si*5:(si+1)*5]=b
        offset+=len(ids)
    assert offset==64
    out["f1_W"]=np.concatenate(fws);out["f1_b"]=np.concatenate(fbs)
    return out,records,details
