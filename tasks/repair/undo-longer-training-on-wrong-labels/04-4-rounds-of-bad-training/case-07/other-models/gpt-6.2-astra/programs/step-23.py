# WHY: Inspect calibration priors on repaired readout weights with several class-neutral incoming-weight metrics.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=150)
M,P=build(base_a=.0145,select_a=.019)
A=M[:,:128];B=P[:,:128]
z=st(A.mean(1)); n=np.linalg.norm(A@uc[:,:12],axis=1)
o=np.ones(128)
for title,wt in [('uniform',o),('aligned norm',n**2),('mild common drive',n*expit(.8*z)),('common drive',n*expit(1.5*z)),('positive weight sum',np.maximum(A,0).sum(1)**2)]:
 w=wt/wt.sum()
 mu=B@w; sd=np.sqrt((B-mu[:,None])**2@w)
 c=-np.cov(mu[good],sd[good])[0,1]/np.var(sd[good],ddof=1)
 val=mu+.85*sd
 print(title, 'slope from good',c,'range good',val[good], 'good-mean minus by others',(val[good].mean()-val)[np.r_[src,targets]])
# Contrast estimates from pair-symmetric weight-coordinate subsets, for very confusable breeds
vi,zo=conn(A,B)
for i,j in [(0,6),(0,9),(6,9),(5,9),(3,8),(4,11),(2,7),(2,5),(7,5),(1,9),(10,9),(3,4)]:
 d=B[i]-B[j]; a=zo[i]+zo[j]; a=st(a)
 print(i,j,'weight diff by joint-connectivity quartile',np.round([d[ii].mean() for ii in np.array_split(a.argsort(),4)],3),' corr with Amean', round(np.corrcoef(d,A.mean(1))[0,1],2))
