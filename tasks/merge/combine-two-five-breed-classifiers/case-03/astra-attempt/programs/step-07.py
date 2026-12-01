# WHY: Improve channel clustering using both incoming filter geometry and outgoing weight products, without evaluating network behavior.
from pathlib import Path
p=Path("/work/weight_merge.py")
p.write_text(p.read_text()+r'''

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

def cluster_twosided(X,M,Gout,k,alpha=.7):
    import heapq
    norms=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",X,M,X),1e-20))
    U=X/norms[:,None]
    G=Gout*np.outer(norms,norms)
    n=len(U)
    for inds in (slice(0,n//2),slice(n//2,n)):
        G[inds,inds]/=np.diag(G)[inds].sum()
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
''')
import numpy as np,sys,json,time
sys.path.insert(0,"/work")
from weight_merge import build_twosided
start=time.time()
out,records,details=build_twosided(np.load("/work/sources.npz"))
np.savez("/work/twosided_merge.npz",**out)
np.savez("/work/twosided_details.npz",**details)
Path("/work/twosided_stats.json").write_text(json.dumps(records,indent=2))
for l,s in records:print(l,s)
print("seconds",time.time()-start)
