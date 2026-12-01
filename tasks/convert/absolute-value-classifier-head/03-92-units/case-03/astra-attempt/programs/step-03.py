# WHY: Compute feature summary statistics and weight-derived moments, without evaluating any network on samples.
import numpy as np
S=np.load("/work/source_arrays.npz")
w,b,a,c=[S[k] for k in ("src_W","src_b","src_A","src_c")]
x=S["calibration"]
mu=x.mean(axis=0)
xc=x-mu
cov=xc.T@xc/len(x)
evals,evecs=np.linalg.eigh(cov)
root=evecs*np.sqrt(np.maximum(evals,0))
m=w@mu+b
t=w@root
sd=np.linalg.norm(t,axis=1)
p=np.column_stack((w,b))
pn=np.linalg.norm(p,axis=1)
u=p/pn[:,None]
D=np.sqrt(np.maximum(0,2-2*np.abs(np.clip(u@u.T,-1,1))))
np.fill_diagonal(D,np.inf)
n=np.argmin(D,axis=1)
q=np.column_stack((t,m))
qn=np.linalg.norm(q,axis=1)
qu=q/qn[:,None]
MD=np.sqrt(np.maximum(0,2-2*np.abs(np.clip(qu@qu.T,-1,1))))
np.fill_diagonal(MD,np.inf)
mn=np.argmin(MD,axis=1)
print("cov spectrum",evals[::-1])
print("i moment_mean moment_sd mean/sd abs_near dist moment_near dist A_cos")
for i in range(128):
    j=n[i]
    ac=a[:,i]@a[:,j]/(np.linalg.norm(a[:,i])*np.linalg.norm(a[:,j]))
    print(f"{i:3} {m[i]: .5f} {sd[i]:.5f} {m[i]/sd[i]: .3f} {j:3} {D[i,j]:.5f} {mn[i]:3} {MD[i,mn[i]]:.5f} {ac: .4f}")
print("close signed pairs",[(i,int(n[i]),round(D[i,n[i]],6),round(float(u[i]@u[n[i]]),6)) for i in range(128) if D[i,n[i]]<.1 and i<n[i]])
np.savez("/work/moments.npz",mu=mu,cov=cov,root=root,mean=m,sd=sd)
