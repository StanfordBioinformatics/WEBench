# WHY: Select trait-group scales by leave-one-row-out reconstruction of supplied weights only; no network behavior is evaluated.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/supplied_weights.npz")
s=np.load("/work/semantic_analysis.npz")
A=z["fc2_w"]; C=A-A.mean(0)
names=["Bengal","Birman","Bombay","BritishShort","EgyptianMau","Ragdoll",
       "Bulldog","PitBull","Basset","Beagle","Cocker","Setter","Havanese",
       "Keeshond","Leonberger","Pinscher","Newfoundland","Pomeranian","Pug","Yorkshire"]
gn=["shape","coat","palette","pattern","spitz"]
Ks=[]
for g in gn:
    x=s[g]
    x=x-x[:20].mean(0)
    x=x/np.sqrt(np.mean(np.sum(x[:20]**2,axis=1)))
    Ks.append(x@x.T)
Ks=np.array(Ks)
one=np.ones(20)
def calc(logw, detailed=False):
    scales=np.exp(logw)
    K=np.einsum("g,gij->ij",scales,Ks)
    H=np.linalg.inv(K[:20,:20]+np.eye(20))
    ho=H@one
    Q=H-np.outer(ho,ho)/(one@ho)
    resid=(Q@A)/np.diag(Q)[:,None]
    mse=np.mean(np.sum(resid**2,axis=1))
    if detailed:
        alpha=Q@K[:20,20]+ho/(one@ho)
        pred=A-resid
        return mse,alpha,pred,scales
    return mse
opt=minimize(calc,np.zeros(5),method="L-BFGS-B",bounds=[(-7,7)]*5,
             options={"maxiter":300,"ftol":1e-12})
mse,alpha,pred,scales=calc(opt.x,True)
v=alpha@C
cs=C@v/(np.linalg.norm(C,axis=1)*np.linalg.norm(v))
pc=pred-A.mean(0)
cos=np.sum(pc*C,axis=1)/(np.linalg.norm(pc,axis=1)*np.linalg.norm(C,axis=1))
print("Weight-only optimization success",opt.success)
print("Weight reconstruction MSE",mse)
print("Group scales",dict(zip(gn,scales)))
print("Mean reconstruction cosine",cos.mean())
print("New direction centered norm",np.linalg.norm(v),"coefficient sum",alpha.sum())
for i in np.argsort(-abs(alpha)):
    print(names[i],"coefficient",round(alpha[i],4),"new direction cosine",round(cs[i],4),
          "LOO weight cosine",round(cos[i],4))
# Also measure a direct, declared coat-shortening analogy.
a=np.zeros(20); a[17]=1; a[15]=.4; a[19]=-.4; a[7]=.2; a[10]=-.2
v2=a@C
print("Coat-shortening analogy norm",np.linalg.norm(v2))
print("Analogy/model cosine",v@v2/(np.linalg.norm(v)*np.linalg.norm(v2)))
np.savez("/work/weighted_semantics.npz",alpha=alpha,group_scales=scales,
         reconstruction_cosines=cos,analogy=a)
