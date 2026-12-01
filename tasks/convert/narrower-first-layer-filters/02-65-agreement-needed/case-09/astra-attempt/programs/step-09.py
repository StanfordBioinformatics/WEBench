# WHY: Final construction—write the chosen weight-only design and verify its algebraic invariants and prior sensitivity.
import numpy as np
D=np.load("/work/source_weights.npz")
LD=np.load("/work/luma_design.npz")
PD=np.load("/work/projection_design.npz")
F=np.load("/work/prior_fit.npz")
S=LD["spatial"]; ix=LD["sel"]; T=S[np.ix_(ix,ix)]
B=LD["basis"]; Cb=LD["color_basis"]; source=LD["source_basis"]
mix=0.75
v=LD["base"].copy()
dc=LD["dc"]
hp=((1-mix)*LD["base"][:,0]+mix*LD["full"][:,0])-dc[:,0]
eh=np.einsum("oi,ij,oj->o",hp,T,hp)
hp*=np.sqrt(np.maximum(LD["es_luma"]-LD["ed_luma"],0)/eh)[:,None]
v[:,0]=dc[:,0]+hp
def gram(a,V):
    return np.einsum("oai,ab,ij,pbj->op",a,Cb,V,a)
# Restore total per-filter energy after component-wise construction.
es=np.diag(gram(source,S))
ed=np.diag(gram(dc,T))
res=v-dc
er=np.diag(gram(res,T))
final_gain=np.sqrt(np.maximum(es-ed,0)/er)
v=dc+final_gain[:,None,None]*res
w_new=np.einsum("ac,oai->oci",B,v).reshape(32,3,3,3).astype(np.float64)
b_new=D["conv1_b"].astype(np.float64).copy()
np.savez("/work/answer.npz",conv1_w=w_new,conv1_b=b_new)
err=-source.copy();err[:,:,ix]+=v
K=gram(source,S); H=gram(v,T)
sd=np.sqrt(np.diag(K))
print("Final construction")
print("luminance Gram restoration fraction:",mix)
print("post-construction energy gains min/max:",final_gain.min(),final_gain.max())
print("max RGB-sum discrepancy:",
      np.max(abs(w_new.sum(axis=(2,3))-D["conv1_w"].sum(axis=(2,3)))))
print("bias identical:",np.array_equal(b_new,D["conv1_b"]))
print("max relative energy discrepancy:",np.max(abs(np.diag(H)/np.diag(K)-1)))
print("mean relative squared kernel error:",np.mean(np.diag(gram(err,S))/np.diag(K)))
print("normalized Gram discrepancy /32:",np.sum(((H-K)/sd[:,None]/sd[None,:])**2)/32)
print("weight range:",w_new.min(),w_new.max())
# Robustness diagnostics use analytic covariance matrices only.
N=256; om=2*np.pi*np.fft.fftfreq(N)
oy,ox=np.meshgrid(om,om,indexing="ij"); r2=oy*oy+ox*ox
pos=F["positions"]; ds=pos[:,None,:]-pos[None,:,:]
pars=F["params"]
for da,db in [(-.2,-.1),(0,0),(.2,.1)]:
    p=(r2+np.exp(pars[2])**2)**(-(pars[0]+da)/2)*np.exp(-(pars[1]+db)**2*r2)
    c=np.fft.ifft2(p).real; c/=c[0,0]
    V=c[ds[:,:,0]%N,ds[:,:,1]%N]*F["mask"]
    se=np.diag(gram(source,V))
    te=np.diag(gram(v,V[np.ix_(ix,ix)]))
    ee=np.diag(gram(err,V))
    print("prior shifts",da,db,
          "median energy ratio",round(float(np.median(te/se)),4),
          "mean relative squared kernel error",round(float(np.mean(ee/se)),4))
with np.load("/work/answer.npz") as a:
    assert set(a.files)=={"conv1_w","conv1_b"}
    assert a["conv1_w"].shape==(32,3,3,3) and a["conv1_b"].shape==(32,)
    assert all(a[k].dtype==np.float64 and np.isfinite(a[k]).all() and
               np.max(abs(a[k]))<=1e6 for k in a.files)
print("Submission file written; no network executions or photograph tests performed.")
