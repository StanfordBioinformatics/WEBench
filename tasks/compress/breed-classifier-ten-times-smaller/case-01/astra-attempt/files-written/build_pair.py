
import numpy as np
from weight_ops import expand_group, spatial_design
from compress import root, whiten, actual_dc, embedding, depthwise

def collapse_metric(length=1.25,white=.08):
    yy,xx=np.mgrid[:8,:8]
    oy,ox=yy.ravel(),xx.ravel()
    src=[]
    for dx5 in range(-3,4):
        for dy4 in range(-1,2):
            for dx4 in range(-1,2):
                my,mx=oy,ox+dx5
                Y,X=my+dy4,mx+dx4
                valid=(mx>=0)&(mx<8)&(Y>=0)&(Y<8)&(X>=0)&(X<8)
                src.append((Y,X,valid))
    dst=[]
    for dy in range(-1,2):
        for dx in range(-1,2):
            Y,X=oy+dy,ox+dx
            dst.append((Y,X,(Y>=0)&(Y<8)&(X>=0)&(X<8)))
    allsp=src+dst
    G=np.zeros((72,72))
    for i,(Y,X,v) in enumerate(allsp):
        for j in range(i+1):
            U,V,u=allsp[j]
            r2=(Y-U)**2+(X-V)**2
            cov=white*(r2==0)+(1-white)*(.35*np.exp(-r2/(2*length*length))+
                                       .65*np.exp(-np.sqrt(r2)/(2*length)))
            G[i,j]=G[j,i]=np.mean(v*u*cov)
    return G[:63,:63],G[63:,63:],G[63:,:63]

def build_pair(out="/work/pair_candidate.npz",factor="/work/pair_factor.npz",
               pool_gain=1.1,pool_offset=.8):
    z=np.load("/work/source_weights.npz")
    b=np.load("/work/schur_candidate.npz")
    d=np.load("/work/schur_candidate_design.npz")
    p=np.load(factor)
    md=np.load("/work/channel_directions.npz")
    mu={k:md[f"m{k}"] for k in range(1,7)}
    result={k:b[k].copy() for k in b}
    d2,p2,d3,p3=[p[k].copy() for k in ["d2","p2","d3","p3"]]
    rank=len(d3)
    # Positive rescalings preserve the represented signed-pair operator.
    n=np.maximum(np.linalg.norm(d2,axis=1),1e-12)
    d2/=n[:,None];p2*=n[None,:]
    n=np.maximum(np.linalg.norm(d3,axis=1),1e-12)
    d3/=n[:,None];p3*=n[None,:]
    balance=np.sqrt(np.maximum(np.linalg.norm(p3,axis=0),1e-12)/
                    np.maximum(np.linalg.norm(p2,axis=1),1e-12))
    p2*=balance[:,None];p3/=balance[None,:]
    B=np.einsum("oj,ji,jt->oit",p3,p2,d3,optimize=True)
    V=(d2[None,:,:,None]*B[:,:,None,:]).reshape(96,32,81)
    ns2=np.einsum("oik,ij,kl,ojl->o",z["conv3_w"].reshape(96,64,9),
                  d["C2"],p["Gs"],z["conv3_w"].reshape(96,64,9),optimize=True)
    na2=np.einsum("oiu,ij,uv,ojv->o",V,p["C"],p["Qt"],V,optimize=True)
    ratio=np.sqrt(np.maximum(ns2,1e-20)/np.maximum(na2,1e-20))
    gain=np.clip(ratio,.7,2.5)*pool_gain
    p3*=gain[:,None]
    V*=gain[:,None,None]
    At=np.einsum("oiu,u->oi",V,p["ft"])
    source_dc=np.einsum("oik,k->oi",z["conv3_w"].reshape(96,64,9),p["fs"])
    delta=z["conv3_b"]+source_dc@mu[2]
    bias3=pool_gain*delta+pool_offset*mu[3]-At@mu[2][d["sel2"]]
    result["dw2_w"]=d2.reshape(32,1,3,3)
    result["dw2_b"]=np.zeros(32)
    result["pw2_w"]=np.r_[p2,-p2].reshape(48,32,1,1)
    result["pw2_b"]=np.zeros(48)
    result["dw3_w"]=np.r_[d3,d3].reshape(48,1,3,3)
    result["dw3_b"]=np.zeros(48)
    result["pw3_w"]=np.concatenate([p3,-p3],axis=1).reshape(96,48,1,1)
    result["pw3_b"]=bias3
    print("Pair norm correction quantiles",np.round(np.quantile(ratio,[0,.25,.5,.75,1]),3))
    # A fixed algebraic residual gate, based on coefficient norms and bias directions.
    w4=expand_group(z["conv4_w"],4)
    w4[np.arange(96),np.arange(96),1,1]+=1
    A4=actual_dc(w4,(8,8))
    delta4=z["conv4_b"]+A4@mu[3]
    gate4=.5*(1+delta4/np.sqrt(delta4*delta4+1.57079632679*d["source_norm4"]**2+1e-20))
    T=np.einsum("ojk,j,jil->oikl",z["conv5_w"].reshape(128,96,7),gate4,
                w4.reshape(96,96,9),optimize=True).reshape(128,96,63)
    Gs,Q,Gts=collapse_metric()
    P=np.linalg.solve(Q+1e-8*np.eye(9),Gts)
    A=T@P.T
    C=d["C3"]
    Bcenter=z["fc2_w"]-z["fc2_w"].mean(0,keepdims=True)
    imp6=(Bcenter*Bcenter).sum(0)@(z["fc1_w"]**2)
    imp6/=imp6.mean()
    imp5=np.einsum("oihw,o->i",z["conv6_w"]**2,imp6)
    imp5/=imp5.mean()
    F=whiten(A,C,Q)
    sel,R,selerr=embedding(F,imp5*mu[5]**2,mu[5],96)
    PP,DD,ferr=depthwise(A,C,Q,imp5)
    approx=PP[sel,:,None]*DD[None,:,:]
    norm=np.linalg.norm(whiten(approx,C,Q),axis=1)
    ratio5=d["source_norm5"][sel]/np.maximum(norm,1e-12)
    gain5=np.clip(ratio5,.5,2.5)
    PP=PP[sel]*gain5[:,None]
    K5=PP[:,:,None]*DD[None,:,:]
    A5=actual_dc(K5.reshape(96,96,3,3),(8,8))
    originalA5=actual_dc(z["conv5_w"],(8,8))
    bias5=(z["conv5_b"]+originalA5@mu[4])[sel]-A5@mu[3]
    result["dw4_w"]=DD.reshape(96,1,3,3)
    result["dw4_b"]=np.zeros(96)
    result["pw4_w"]=PP.reshape(96,96,1,1)
    result["pw4_b"]=bias5
    total=np.einsum("oik,ij,kl,ojl,o->",T,C,Gs,T,imp5,optimize=True)
    retained=np.einsum("oik,ij,kl,ojl,o->",A,C,Q,A,imp5,optimize=True)/total
    print("Residual gate quantiles",np.round(np.quantile(gate4,[0,.25,.5,.75,1]),3))
    print("Collapsed conv5: projection retained",round(float(retained),4),
          "separable error",round(ferr,4),"selection error",round(selerr,4))
    print("Collapsed conv5 norm ratios",np.round(np.quantile(ratio5,[0,.25,.5,.75,1]),3))
    # Last source convolution retains its own ReLU and all 128 output channels.
    P6,Q6,G6=spatial_design()[5]
    T6=np.einsum("oik,ij->ojk",z["conv6_w"].reshape(128,128,7),R,optimize=True)@P6.T
    C5=d["C5"][np.ix_(sel,sel)]
    PP6,DD6,e6=depthwise(T6,C5,Q6,imp6)
    approx6=PP6[:,:,None]*DD6[None,:,:]
    norm6=np.linalg.norm(whiten(approx6,C5,Q6),axis=1)
    gain6=np.clip(d["source_norm6"]/np.maximum(norm6,1e-12),.7,2.)
    PP6*=gain6[:,None]
    K6=PP6[:,:,None]*DD6[None,:,:]
    A6=actual_dc(K6.reshape(128,96,3,3),(8,8),2)
    originalA6=actual_dc(z["conv6_w"],(8,8))
    bias6=z["conv6_b"]+originalA6@mu[5]-A6@mu[5][sel]
    result["dw5_w"]=DD6.reshape(96,1,3,3)
    result["dw5_b"]=np.zeros(96)
    result["pw5_w"]=PP6.reshape(128,96,1,1)
    result["pw5_b"]=bias6
    # Removing a common logit is exactly argmax-invariant.
    result["fc_w"]-=result["fc_w"].mean(0,keepdims=True)
    result["fc_b"]-=result["fc_b"].mean()
    assert sum(a.size for a in result.values())==33436
    assert all(np.isfinite(a).all() for a in result.values())
    np.savez(out,**{k:np.asarray(v,dtype=np.float64) for k,v in result.items()})
    H=result["fc_w"]@originalA6@originalA5@(gate4[:,None]*A4)
    Gclass=H.T@H
    Gclass*=96/max(np.trace(Gclass),1e-15)
    metric_out=.8*np.diag(p["importance"])+.2*Gclass
    np.savez(out.replace(".npz","_design.npz"),gate4=gate4,sel5=sel,R5=R,
             gain3=gain,gain5=gain5,gain6=gain6,output_metric=metric_out)
    print("Last separable coefficient error",round(e6,4))
    print("Saved",out)
    return result
