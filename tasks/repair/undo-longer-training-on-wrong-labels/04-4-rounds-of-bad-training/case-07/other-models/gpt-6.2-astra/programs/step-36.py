# WHY: Test specificity and robustness of the shared missing-label weight residual using permutation and trimming controls.
exec(open('/work/repair.py').read())
M,P=refined();A=M[:,:128];B=P[:,:128];vi,zo=conn(A,B)
G=np.c_[np.ones(128),A.mean(1),A@uc[:,:14]]
F=E-G@np.linalg.pinv(G); R=B@F
g1,g2=[np.r_[t,ss] for t,ss in zip(targets,Gs)]
np.set_printoptions(precision=3,suppress=True,linewidth=155)
for limit in [1,.12,.08]:
 Rc=np.clip(R,-limit,limit)
 a=np.stack([Rc[g1[g1!=i]].mean(0)-Rc[i] for i in g1])
 b=np.stack([Rc[g2[g2!=i]].mean(0)-Rc[i] for i in g2])
 print('clip',limit,'cross-group covariance x1000 for different choices of recipient (actual top left)')
 print(np.cov(a,b)[:4,4:]*1000)
 print('cov among role averages of residual: dog missing, cat missing, each target, good mean')
 rr=np.stack([Rc[g1[1:]].mean(0),Rc[g2[1:]].mean(0),Rc[g1[0]],Rc[g2[0]],Rc[good].mean(0)])
 print(np.cov(rr)*1000)
rs=R[src].mean(0); rt=R[targets].mean(0); ru=R[good].mean(0)
print('std mean missing / targets / good and corr missing with targets/good')
print(rs.std(),rt.std(),ru.std(),np.corrcoef(rs,rt)[0,1],np.corrcoef(rs,ru)[0,1])
print('tail levels of row group means')
print(np.percentile(np.stack([rs,rt,ru]),[0,5,25,50,75,95,100],axis=1).T)
# Which rows tend to show the cross-group effect, independently of their own weight?
for s in src:
 opp=[k for k in src if W['mislabel_matrix'][k].argmax()!=W['mislabel_matrix'][s].argmax()]
 foo=R[opp].mean(0)
 print(s,'slope/corr with other group missing-label residual',round((R[s]@foo)/(foo@foo),2),round(np.corrcoef(R[s],foo)[0,1],2))
