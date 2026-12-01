# WHY: Analyze input/output weight alignments and moment-based bounds, without evaluating any example or network activation.
import numpy as np
z=np.load("/work/source_arrays.npz"); S=z["S"]; b=z["b"]; A=z["A"]
lo=z["lo"]; hi=z["hi"]
X=np.asarray(W["calibration"])
mu=np.mean(X,axis=0)
cov=np.cov(X,rowvar=False,bias=True)
T=np.column_stack([S,b]); nt=np.linalg.norm(T,axis=1); U=T/nt[:,None]
sim=U@U.T; np.fill_diagonal(sim,0)
nm=np.linalg.norm(A,axis=0)
mean=S@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",S,cov,S),0))
lb=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
ub=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("NEAR PAIRS: i j input cosine output cosine output-combined-norm/(sum norms)")
pairs=[]
used=set()
for i in range(128):
    j=np.argmax(abs(sim[i]))
    if j<i and abs(sim[i,j])>.999:
        pairs.append((j,i))
        co=A[:,i]@A[:,j]/(nm[i]*nm[j])
        B=A[:,i]*nt[i]+A[:,j]*nt[j]
        print(j,i, "%.9f %.6f %.6f"%(sim[i,j],co,np.linalg.norm(B)/(nm[i]*nt[i]+nm[j]*nt[j])))
        used|={i,j}
print("UNITS: index input_norm bias effective_output_norm summary_mean/sd mean sd interval")
for i in range(128):
    print("%3d%s %.4f %8.4f %.4f %8.2f %8.3f %7.3f [%7.2f,%7.2f]"%
          (i,"*" if i in used else " ",np.linalg.norm(S[i]),b[i],nt[i]*nm[i],
           mean[i]/max(sd[i],1e-20),mean[i],sd[i],lb[i],ub[i]))
print("covariance eigenvalue percentiles",np.percentile(np.linalg.eigvalsh(cov),[0,10,25,50,75,90,100]))
np.savez("/work/moments.npz",mu=mu,cov=cov)
np.save("/work/pairs.npy",np.array(pairs))
