# WHY: Analyze paired weight factors and summary-statistic bounds, not per-vector activations.
import numpy as np
D=np.load('/work/source_arrays.npz')
S,b,A,c,lo,hi,cal=(D[k] for k in ['S','b','A','c','lo','hi','cal'])
mu=cal.mean(axis=0); cov=np.cov(cal,rowvar=False,bias=True)
np.savez('/work/moments.npz',mu=mu,cov=cov)
Z=np.column_stack([S,b])
nr=np.linalg.norm(Z,axis=1); sn=np.linalg.norm(S,axis=1); an=np.linalg.norm(A,axis=0)
zn=Z/nr[:,None]; sim=zn@zn.T
pairs=[(i,j) for i in range(128) for j in range(i) if abs(sim[i,j])>.999]
print('PAIRS: i j scale, row relative residual, effective abs coeff norm, affine coeff norm, individual norms')
paired={}
for i,j in pairs:
    scale=Z[i]@Z[j]/(Z[j]@Z[j])
    res=Z[i]-scale*Z[j]
    ab=(A[:,j]+abs(scale)*A[:,i])/2
    lin=(A[:,j]+scale*A[:,i])/2
    print(i,j,'scale',round(scale,6),'rowres',round(np.linalg.norm(res)/nr[i],6),
          'abs',round(np.linalg.norm(ab),6),'lin',round(np.linalg.norm(lin),6),
          'Anorms',round(an[i],5),round(an[j],5))
    paired[i]=j; paired[j]=i
m=S@mu+b
sd=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',S,cov,S),0))
print('ROWS: id paired Wnorm bias Anorm moment_mean moment_sd mean/sd')
for i in range(128):
    print(i,paired.get(i,-1),*(round(float(x),6) for x in [sn[i],b[i],an[i],m[i],sd[i],m[i]/sd[i]]))
print('Near collinear output pairs')
aa=A/an
cos=aa.T@aa
colpairs=sorted([(abs(cos[i,j]),cos[i,j],i,j) for i in range(128) for j in range(i)],reverse=True)
print(colpairs[:45])
