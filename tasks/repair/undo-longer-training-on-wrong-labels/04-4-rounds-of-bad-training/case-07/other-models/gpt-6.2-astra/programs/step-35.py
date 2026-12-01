# WHY: Look for excess covariance and shared outliers across missing-label readout rows after removing ordinary path alignment.
exec(open('/work/repair.py').read())
M,P=refined();A=M[:,:128];B=P[:,:128]
np.set_printoptions(precision=3,suppress=True,linewidth=165)
ordr=np.r_[src,targets,good]
G=np.c_[np.ones(128),A.mean(1),A@uc[:,:14]]
K=G@np.linalg.pinv(G)
R=B@(E-K)
print('residual cov x1000 ordered',ordr)
print(np.cov(R[ordr])*1000)
r1=R[src].mean(0);r2=R[targets].mean(0);r3=R[good].mean(0)
d=r1-(2*r2+4*r3)/6
print("shared contrast stats mean/sd and tails",d.mean(),d.std(),np.percentile(d,[0,5,10,25,50,75,90,95,100]))
print("extreme negative and positive contrast units")
for j in np.r_[np.argsort(d)[:8],np.argsort(d)[-4:]]:
 print(j,'d',round(d[j],3),'A mean',round(A[j].mean(),3),'R src, target, good',np.round(R[ordr,j],2))
print("common contrast residual correlations against alignment & degree proxies")
vi,zo=conn(A,B)
for x in [B.mean(0),np.linalg.norm(A@uc[:,:12],axis=1),A.mean(1), np.abs(zo).mean(0),zo[src].max(0), zo[src].min(0),zo[good].max(0)]:
 print(round(np.corrcoef(d,x)[0,1],3),end=' ')
print()
