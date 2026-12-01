# WHY: Compute weight-and-moment bounds for cancellation residuals and rank affine-replacement margins.
import numpy as np
s=np.load("/work/source_arrays.npz")
t=np.load("/work/input_moments.npz")
w,b,a=s["src_W"],s["src_b"],s["src_A"]
mu,cov=t["mu"],t["cov"]
p=np.c_[w,b]
G=np.empty((129,129))
G[:128,:128]=cov+np.outer(mu,mu)
G[:128,128]=mu
G[128,:128]=mu
G[128,128]=1.
labels=np.load("/work/weight_groups.npz")["labels"]
groups=[np.flatnonzero(labels==g) for g in np.unique(labels)]
cancels=[]
for g in groups:
    if len(g)<2: continue
    orient=np.sign(p[g]@p[g[0]])
    M=(a[:,g]/2)@(orient[:,None]*p[g])
    denom=sum(np.linalg.norm(a[:,i])*np.linalg.norm(p[i])/2 for i in g)
    if np.linalg.norm(M)/denom<.02:
        cancels.append(g)
        i,j=g
        # Lipschitz bound: combine almost-parallel absolute arguments before dropping this group.
        k=abs((p[i]@G@p[j])/(p[j]@G@p[j]))
        orientij=np.sign(p[i]@p[j])
        r=p[i]-orientij*k*p[j]
        bound=.5*(np.linalg.norm(a[:,i])*np.sqrt(max(0,r@G@r))
                  +np.linalg.norm(k*a[:,i]+a[:,j])*np.sqrt(max(0,p[j]@G@p[j])))
        print("cancelling group",g.tolist(),"combined weight moment norm",
              np.sqrt(max(0,np.trace(M@G@M.T))),
              "Lipschitz RMS upper bound / sqrt(12)",bound/np.sqrt(12))
single=np.array([g[0] for g in groups if len(g)==1])
m=w@mu+b
sd=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",w,cov,w)))
r=np.abs(m)/sd
print("Singletons with |moment margin| > 1:")
for i in single[np.argsort(-r[single])]:
    if r[i]<=1: continue
    print(int(i),"ratio",round(float(r[i]),4),
          "output-scaled sd",round(float(np.linalg.norm(a[:,i])*sd[i]/np.sqrt(12)),6),
          "weight margin priority",round(float(np.linalg.norm(a[:,i])*sd[i]/(1+r[i])**6),8))
np.savez("/work/affine_moment_matrix.npz",G=G)
