# WHY: Examine weight-only compression costs in the permitted mean/covariance metric.
import numpy as np
D=np.load('/work/source_arrays.npz'); Q=np.load('/work/input_stats.npz')
B=np.load('/work/algebraic_base.npz')
mu,cov=Q['mu'],Q['cov']
V,d,C,ids=B['V'],B['d'],B['C'],B['ids']
# Include the two negative-mean units whose moment ratios were closest to zero.
for i in (20,26):
    V=np.vstack([V,D['src_W'][i]])
    d=np.r_[d,D['src_b'][i]]
    C=np.c_[C,.5*D['src_A'][:,i]]
    ids=np.r_[ids,str(i)]
means=V@mu+d
Gram=V@cov@V.T+np.outer(means,means)
nr=np.sqrt(np.diag(Gram))
cos=Gram/nr[:,None]/nr[None,:]
eff=C*nr
on=np.linalg.norm(eff,axis=0)
ranked=[]
for i in range(len(V)):
    for j in range(i+1,len(V)):
        # Lipschitz RMS upper bound obtained by using one of the two
        # aligned, normalized directions as a shared absolute-value input.
        dist=np.sqrt(max(0,2-2*abs(cos[i,j])))
        cost=min(on[i],on[j])*dist
        ranked.append((cost,i,j,cos[i,j],eff[:,i]@eff[:,j]/(on[i]*on[j])))
print('Lowest pairwise merge bounds: RMS norm across outputs, IDs, input cosine, output cosine')
for cost,i,j,co,ao in sorted(ranked)[:45]:
    print(round(cost,6),ids[i],ids[j],round(co,6),round(ao,6),round(on[i],5),round(on[j],5))
print('Smallest second-moment output scales')
for i in np.argsort(on)[:20]:
    print(ids[i],round(on[i],6),'mean/sd',round(means[i]/np.sqrt(V[i]@cov@V[i]),5))
print('Total covariance trace',np.trace(cov))
print('Fractions in top input eigenspaces',
      [(k,float(np.sum(np.linalg.eigvalsh(cov)[-k:])/np.trace(cov))) for k in (4,8,12,16,24,32)])
