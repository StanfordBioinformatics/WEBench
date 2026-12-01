# WHY: Compare robust readout-level summaries for affected versus unaffected labels with and without incoming-degree weighting.
exec(open('/work/repair.py').read())
M,P=finalbuild(.80);A=M[:,:128];B=P[:,:128]
np.set_printoptions(precision=4,suppress=True,linewidth=150)
n=np.linalg.norm(A@uc[:,:14],axis=1)
for wt in [np.ones(128),n**2,n*expit(.6*st(A.mean(1))),np.maximum(A,0).mean(1)**1.5]:
 w=wt/wt.sum()
 mu=B@w;sd=np.sqrt((B-mu[:,None])**2@w)
 val=mu+.85*sd
 print('group averages src, target, good; residual good mean minus per row')
 print([round(val[k].mean(),4) for k in [src,targets,good]],np.round(val[good].mean()-val,4))
