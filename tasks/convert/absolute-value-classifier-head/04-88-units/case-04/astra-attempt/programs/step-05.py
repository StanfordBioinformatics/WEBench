# WHY: Build an algebraic absolute-value decomposition and bound candidate merges using second moments only.
import numpy as np
Z=np.load('/work/source_arrays.npz'); T=np.load('/work/stats.npz')
G=np.load('/work/geometry.npz'); H=np.load('/work/partition.npz')
S,b,A=Z['src_W'],Z['src_b'],Z['src_A']; mu,cov=T['mu'],T['cov']
P=np.c_[S,b]; r=G['norm']; labs=G['labels']
M=np.zeros((129,129)); M[:128,:128]=cov+np.outer(mu,mu)
M[:128,128]=mu; M[128,:128]=mu; M[128,128]=1
Ps=[]; Cs=[]; ids=[]; merge_bounds=[]
for lab in np.unique(labs[H['normal']]):
 ix=np.where(labs==lab)[0]
 u=P[ix]/r[ix,None]
 signs=np.sign(u@u[0])
 u*=signs[:,None]
 out=A[:,ix]*r[ix]
 w=np.linalg.norm(out,axis=0)
 p=np.average(u,axis=0,weights=w)
 cc=out.sum(axis=1)*.5
 Ps.append(p); Cs.append(cc); ids.append(ix.tolist())
 E=u-p
 bound=.5*np.sum(w*np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',E,M,E),0)))/np.sqrt(12)
 merge_bounds.append(bound)
Ps=np.array(Ps); Cs=np.array(Cs).T
print("base groups",len(ids),"split merge Lipschitz RMS sum bound",sum(merge_bounds))
t=np.sqrt(np.einsum('ij,jk,ik->i',Ps,M,Ps))
Q=Ps/t[:,None]; B=Cs*t
D=Q@M@Q.T
a=np.linalg.norm(B,axis=0)
pairs=[]
for i in range(len(ids)):
 for j in range(i+1,len(ids)):
  cos=D[i,j]
  bound=2*a[i]*a[j]/(a[i]+a[j])*np.sqrt(max(0,2*(1-abs(cos))))/np.sqrt(12)
  outcos=B[:,i]@B[:,j]/a[i]/a[j]
  pairs.append((bound,i,j,cos,outcos))
for bound,i,j,cos,outcos in sorted(pairs)[:35]:
 print(ids[i],ids[j],"bound",round(bound,6),"input cosine",round(cos,5),"output cosine",round(outcos,5))
np.savez('/work/abs_base.npz',P=Ps,C=Cs,M=M,ids=np.array([v[0] for v in ids]),merge_bounds=merge_bounds)
