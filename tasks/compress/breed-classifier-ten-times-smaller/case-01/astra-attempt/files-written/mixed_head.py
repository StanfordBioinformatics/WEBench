
import numpy as np
from compress import whiten, embedding, actual_dc
from weight_ops import spatial_design

def mixed_head(source="/work/pair_margin_candidate.npz",
               out="/work/mixed_candidate.npz",head_count=32,blend=.5,attention_gain=False,pool_metrics=False):
    z=np.load("/work/source_weights.npz")
    s={k:v.copy() for k,v in np.load(source).items()}
    pd=np.load(source.replace(".npz","_design.npz"))
    d=np.load("/work/schur_candidate_design.npz")
    md=np.load("/work/channel_directions.npz")
    mu=md["m6"]
    A=z["fc1_w"]
    B=z["fc2_w"]-z["fc2_w"].mean(0,keepdims=True)
    b2=z["fc2_b"]-z["fc2_b"].mean()
    slope=d["head_slope"];correction=d["head_correction"]
    attention=d["attention_direction"]
    Chead=d["C6"]
    if pool_metrics:
        pooling=np.load("/work/pooling_metrics.npz")
        attention=pooling["attention_direction"]
        Chead=pooling["head_metric"]
    alpha=np.ones(128)
    if attention_gain:
        alpha=np.maximum(.05,1+attention/np.maximum(mu,1e-12))
        A=A*alpha[None,:]
        signed=A@mu+z["fc1_b"]
        energy=2.141592653589793*np.einsum("oi,ij,oj->o",A,Chead,A,optimize=True)
        slope=.5*(1+signed/np.sqrt(signed*signed+1.570796326794897*energy+1e-20))
        correction=.398942280401433*energy/np.sqrt(signed*signed+energy+1e-20)
        attention=np.zeros(128)
        print("Attention gain quantiles",np.round(np.quantile(alpha,[0,.25,.5,.75,1]),4))
    rownorm=np.sqrt(np.maximum(np.einsum("oi,ij,oj->o",A,Chead,A,optimize=True),0))
    score=np.linalg.norm(B,axis=0)*rownorm*np.sqrt(slope*(1-slope))
    hs=np.sort(np.argsort(score)[-head_count:])
    H=B@(slope[:,None]*A)
    hb=B@(slope*z["fc1_b"]+correction)+b2+H@attention
    Hdirect=H-blend*B[:,hs]@(slope[hs,None]*A[hs])
    hbdirect=hb-blend*B[:,hs]@(
        slope[hs]*z["fc1_b"][hs]+correction[hs]+slope[hs]*(A[hs]@attention))
    PW=s["pw5_w"].reshape(128,96)
    DW=s["dw5_w"].reshape(96,9)
    K=PW[:,:,None]*DW[None,:,:]
    C5=d["C5"][np.ix_(pd["sel5"],pd["sel5"])]
    Q=spatial_design()[5][1]
    F=whiten(K,C5,Q)
    importance=(Hdirect*Hdirect).sum(0)
    path=(B*B).sum(0)@(A*A)
    importance+=.1*importance.mean()*path/path.mean()
    sel,R,error=embedding(F,importance*mu*mu,mu,128-head_count)
    offset=mu-R@mu[sel]
    newPW=np.vstack([PW[sel],.5*A[hs]@PW])
    delta6=z["conv6_b"]+actual_dc(z["conv6_w"],(8,8))@md["m5"]
    newb=np.r_[s["pw5_b"][sel],
               .5*A[hs]@s["pw5_b"]+
               A[hs]@(mu-.5*delta6+attention)+z["fc1_b"][hs]]
    s["pw5_w"]=newPW.reshape(128,96,1,1)
    s["pw5_b"]=newb
    s["fc_w"]=np.concatenate([Hdirect@R,blend*B[:,hs]],axis=1)
    s["fc_b"]=hbdirect+Hdirect@offset
    s["fc_w"]-=s["fc_w"].mean(0,keepdims=True)
    s["fc_b"]-=s["fc_b"].mean()
    assert sum(a.size for a in s.values())==33436
    assert all(np.isfinite(a).all() for a in s.values())
    np.savez(out,**{k:np.asarray(v,dtype=np.float64) for k,v in s.items()})
    np.savez(out.replace(".npz","_design.npz"),head_indices=hs,feature_indices=sel,
             R6=R,head_blend=blend,selection_error=error,attention_gain=alpha)
    print("Mixed-head feature coefficient error",round(error,5))
    print("Retained head coefficient-score fraction",
          round(float(score[hs].sum()/score.sum()),4))
    print("Maximum absolute submitted coefficient",max(float(abs(a).max()) for a in s.values()))
    print("Saved",out)
    return s
