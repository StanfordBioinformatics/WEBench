# WHY: Build algebraic representatives of duplicate hyperplanes and inspect covariance-weighted merge bounds and unit strengths.
import numpy as np
s=np.load("/work/source_arrays.npz"); st=np.load("/work/summaries.npz"); cl=np.load("/work/classification.npz")
w,b,a=s["src_W"],s["src_b"],s["src_A"]; t=np.c_[w,b]
lab=np.load("/work/structure.npz")["labels"]
mu,cov=st["mean"],st["cov"]
G=np.zeros((129,129)); G[:128,:128]=cov+np.outer(mu,mu); G[:128,128]=mu; G[128,:128]=mu; G[128,128]=1
rows=[]; cols=[]; ids=[]
for k in cl["core_labels"]:
 g=np.where(lab==k)[0]; norms=np.linalg.norm(t[g],axis=1)
 U=t[g]/norms[:,None]; signs=np.sign(U@U[0]); U*=signs[:,None]
 B=.5*a[:,g]*norms
 C=B.sum(axis=1)
 # Output-space projection of weight products, not a fit to activations or outputs.
 T=C@(B@U)/(C@C)
 rows.append(T); cols.append(C); ids.append(g[0])
T=np.array(rows); C=np.array(cols).T; ids=np.array(ids)
m=T[:,:128]@mu+T[:,128]
sd=np.sqrt(np.einsum("ij,jk,ik->i",T[:,:128],cov,T[:,:128]))
cn=np.linalg.norm(C,axis=0)
P=T@G@T.T
corr=P/np.sqrt(np.outer(np.diag(P),np.diag(P)))
cc=C.T@C/np.outer(cn,cn)
print("Core summary (id, abs contribution Lipschitz RMS scale, mean/SD, Cnorm):")
for k in np.argsort(cn*sd):
 print(ids[k],round(cn[k]*sd[k]/np.sqrt(12),6),round(m[k]/sd[k],4),round(cn[k],5))
pairs=[]
for i in range(len(T)):
 for j in range(i):
  sign=1 if P[i,j]>=0 else -1
  # Triangle/Lipschitz bound for a shared weighted-average direction.
  distance=np.sqrt(max(P[i,i]+P[j,j]-2*sign*P[i,j],0))
  bound=2*cn[i]*cn[j]/(cn[i]+cn[j])*distance/np.sqrt(12)
  pairs.append((bound,ids[j],ids[i],corr[i,j],cc[i,j]))
print("Smallest 45 merge bounds (RMS, ids, input correlation, output cosine)")
for v in sorted(pairs)[:45]: print(tuple(round(float(x),7) for x in v))
np.savez("/work/core.npz",T=T,C=C,ids=ids,G=G,mean=m,sd=sd)
