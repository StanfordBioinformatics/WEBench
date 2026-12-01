# WHY: Balance source weight-tensor errors and apply capped nonnegative least-squares corrections between weight tensors.
from pathlib import Path
p=Path("/work/weight_merge.py")
text=p.read_text()
text=text.replace("def cluster_twosided(X,M,Gout,k,alpha=.7):",
                  "def cluster_twosided(X,M,Gout,k,alpha=.7,balance=0.):")
text=text.replace('    q=np.diag(G).copy()\n    Gin=',
                  '    G[:n//2,:n//2]*=np.exp(balance)\n    G[n//2:,n//2:]*=np.exp(-balance)\n    q=np.diag(G).copy()\n    Gin=')
text+=r'''

def normalized_problem(X,M,Gout):
    norms=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",X,M,X),1e-20))
    U=X/norms[:,None]
    G=Gout*np.outer(norms,norms)
    n=len(X)
    for ix in (slice(0,n//2),slice(n//2,n)):
        G[ix,ix]/=np.diag(G)[ix].sum()
    return norms,U,G

def simplex_projection(V,mass):
    sv=np.sort(V,axis=1)[:,::-1]
    css=np.cumsum(sv,axis=1)-mass
    idx=np.arange(1,V.shape[1]+1)
    ok=sv-css/idx>0
    rho=ok.sum(1)-1
    theta=css[np.arange(len(V)),rho]/(rho+1)
    return np.maximum(V-theta[:,None],0)

def refine_map(X,M,Gout,C,T,cap=.15,alpha=.7,ridge=.05):
    norms,U,G=normalized_problem(X,M,Gout)
    q=np.diag(G)
    P0=T/norms[:,None]
    lower=(1-cap)*P0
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
        new=lower+simplex_projection(Y-grad/lips-lower,cap)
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
           "iterations":it+1}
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
'''
p.write_text(text)
import numpy as np,sys,json,time
sys.path.insert(0,"/work")
from weight_merge import build_balanced
t=time.time()
out,records,details=build_balanced(np.load("/work/sources.npz"))
np.savez("/work/balanced_merge.npz",**out)
np.savez("/work/balanced_details.npz",**details)
Path("/work/balanced_stats.json").write_text(json.dumps(records,indent=2))
for l,s in records: print(l,s)
print("seconds",time.time()-t)
