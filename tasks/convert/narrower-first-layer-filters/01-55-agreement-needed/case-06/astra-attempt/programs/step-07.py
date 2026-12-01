# WHY: Measure padding-aware weight errors using validity-mask geometry and
# analytic covariance matrices; no images or network activations are computed.
import numpy as np
S=np.load("/work/source_weights.npz")
D=np.load("/work/projection_design.npz")
Q=D["Q"]; pos=D["coords"]; inner=D["inner"]
Cs=D["covariances"]; lam=D["colour_scales"]
w=S["conv1_w"].reshape(32,45)
ys,xs=np.meshgrid(2*np.arange(32),2*np.arange(32),indexing="ij")
centres=np.stack([ys.ravel(),xs.ravel()],axis=1)
valid=((centres[:,None,:]+pos[None,:,:]>=0)&
       (centres[:,None,:]+pos[None,:,:]<64)).all(axis=2).astype(float)
h=valid.mean(axis=0)
H=valid.T@valid/len(valid)
# Infer a colour-mean direction from the folded-bias/DC weight relation.
dceff=(S["conv1_w"].reshape(32,3,15)*h).sum(axis=2)
coef=np.linalg.lstsq(np.column_stack([np.ones(32),dceff]),S["conv1_b"],rcond=None)[0]
mu=-coef[1:]
C=np.einsum("ac,ad,a,aij->cidj",Q,Q,lam,Cs).reshape(45,45)
Cmask=np.tile(H,(3,3))*C
mucov=np.einsum("c,d,ij->cidj",mu,mu,H-h[:,None]*h[None,:]).reshape(45,45)
Ceff=Cmask+mucov
interior=valid.all(axis=1)
Hb=valid[~interior].T@valid[~interior]/sum(~interior)
Cb=np.tile(Hb,(3,3))*C
take=np.concatenate([15*c+inner for c in range(3)])
print("Interior fraction:",interior.mean())
print("Inferred colour-mean direction:",mu,"bias/DC residual RMS",
      np.sqrt(np.mean((S["conv1_b"]-np.column_stack([np.ones(32),dceff])@coef)**2)))
print("Padding factors:\n",h.reshape(3,5))
def norms(a,M):
    return np.einsum("oi,ij,oj->o",a,M,a)
for name in ["projection","half_restore","restore"]:
    t=np.load("/work/"+name+".npz")["conv1_w"].reshape(32,27)
    emb=np.zeros_like(w);emb[:,take]=t
    e=emb-w
    print(name,
          "interior error",np.mean(norms(e,C)/norms(w,C)),
          "border-only error",np.mean(norms(e,Cb)/norms(w,Cb)),
          "padding-aware error",np.mean(norms(e,Ceff)/norms(w,Ceff)))
np.savez("/work/padding_metric.npz",valid=valid,marginal=h,pair=H,
         inferred_mean=mu,interior_covariance=C,effective_covariance=Ceff,take=take)
