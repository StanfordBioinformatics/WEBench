# WHY: Use weight norms to assess the metric and quantify a constrained kernel projection.
import numpy as np
z=np.load("/work/metric_grid.npz")
w=np.asarray(W["conv1_w"],dtype=float).reshape(32,3,15)
v=np.asarray(W["conv2_w"],dtype=float)
out_raw=np.sum(v*v,axis=(0,2,3))
vnorm=v/np.sqrt(np.sum(v*v,axis=(1,2,3),keepdims=True))
out_bal=np.sum(vnorm*vnorm,axis=(0,2,3))
scores=z["scores"]; residuals=z["norm_residuals"]
rows=[]
for i in range(len(scores)):
    r=residuals[i]
    line=[]
    for t in [out_raw,out_bal]:
        x=np.log(t);x-=x.mean()
        y=r-r.mean()
        beta=np.dot(x,y)/np.dot(x,x)
        rms=np.sqrt(np.mean((y-beta*x)**2))
        line.append((rms,beta))
    rows.append((line[1][0],i,line))
print("Best metrics after accounting for downstream norm variation:")
for corrected,i,line in sorted(rows)[:10]:
    print("alpha,blur =",scores[i,1:],
          "raw norm RMS/exponent =",np.round(line[0],4),
          "row-balanced RMS/exponent =",np.round(line[1],4))
i=int(np.argmin(scores[:,0]))
K=z["metrics"][i];C=z["covariances"][i]
inner=np.array([5*y+x for y in range(3) for x in range(1,4)])
Kii=K[np.ix_(inner,inner)]
T=np.linalg.solve(Kii,K[inner,:]) # map 15 source coefficients to 9 target coefficients
one=np.ones(9)
u=np.linalg.solve(Kii,one)
T+=np.outer(u/(one@u),np.ones(15)-one@T)
wp=np.einsum("ts,ocs->oct",T,w)
orig=np.einsum("ocs,st,odt,cd->o",w,K,w,C)
ret=np.einsum("ocs,st,odt,cd->o",wp,Kii,wp,C)
embedded=np.zeros_like(w);embedded[:,:,inner]=wp
err=w-embedded
loss=np.einsum("ocs,st,odt,cd->o",err,K,err,C)
np.set_printoptions(precision=4,suppress=True,linewidth=150)
print("Projection for left outer top, middle, bottom pixels (transposed coefficient map):")
for j in [0,5,10]:
    print(T[:,j].reshape(3,3))
print("Projected/source metric energy:",ret/orig)
print("Relative squared projection error:",loss/orig)
print("DC preservation maximum error:",np.max(np.abs(w.sum(2)-wp.sum(2))))
print("Mean relative error:",np.mean(loss/orig))
np.savez("/work/projection_diagnostic.npz",T=T,K=K,C=C,projected=wp,
         source_energy=orig,projected_energy=ret,relative_error=loss/orig)
