# WHY: Build structural absolute-value factors and rank possible additional merges
# using covariance-weighted distances between weight tensors only.
import numpy as np
F=np.load("/work/source_arrays.npz"); T=np.load("/work/summaries.npz"); K=np.load("/work/structure.npz")
S=F["src_W"]; b=F["src_b"]; A=F["src_A"]; mu=T["mean"]; cov=T["cov"]
n=np.linalg.norm(S,axis=1); Z=np.column_stack([S,b])/n[:,None]; B=A*n
ev,Q=np.linalg.eigh(cov); R=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
Vs=[]; Cs=[]; labels=[]
for i,j,s in K["pairs"]:
    coeff=.5*(B[:,i]+B[:,j])
    v=((coeff@(.5*B[:,i]))*Z[i]+(coeff@(.5*B[:,j]))*s*Z[j])/(coeff@coeff)
    Vs.append(v); Cs.append(coeff); labels.append([int(i),int(j)])
for i in K["singles"]:
    Vs.append(Z[i]); Cs.append(.5*B[:,i]); labels.append([int(i)])
Vs=np.array(Vs); Cs=np.array(Cs).T
X=np.column_stack([Vs[:,:128]@R,Vs[:,:128]@mu+Vs[:,128]])
sc=np.linalg.norm(X,axis=1); Xn=X/sc[:,None]; Cn=Cs*sc
records=[]
for i in range(len(Vs)):
    for j in range(i+1,len(Vs)):
        s=1 if Xn[i]@Xn[j]>=0 else -1
        ct=Cn[:,i]+Cn[:,j]
        vm=((ct@Cn[:,i])*Xn[i]+(ct@Cn[:,j])*s*Xn[j])/(ct@ct)
        score=(np.linalg.norm(Cn[:,i])*np.linalg.norm(Xn[i]-vm)+
               np.linalg.norm(Cn[:,j])*np.linalg.norm(s*Xn[j]-vm))/np.sqrt(12)
        matrix_res=np.outer(Cn[:,i],Xn[i])+np.outer(Cn[:,j],s*Xn[j])-np.outer(ct,vm)
        records.append((score,i,j,s,float(np.linalg.norm(Xn[i]-s*Xn[j])),
                        float(np.linalg.norm(matrix_res)/np.sqrt(12)),
                        float(Cn[:,i]@Cn[:,j]/np.linalg.norm(Cn[:,i])/np.linalg.norm(Cn[:,j]))))
for score,i,j,s,dist,res,oc in sorted(records)[:35]:
    print(labels[i],labels[j],"bound",round(score,5),"orientation",s,
          "direction distance",round(dist,5),"product residual",round(res,5),"output cosine",round(oc,5))
print("Smallest absolute-factor weight norms:")
for i in np.argsort(np.linalg.norm(Cn,axis=0))[:15]:
    print(labels[i],round(float(np.linalg.norm(Cn[:,i])/np.sqrt(12)),5))
np.savez("/work/base_factors.npz",Z=Vs,C=Cs,R=R,labels=np.array([str(x) for x in labels]))
