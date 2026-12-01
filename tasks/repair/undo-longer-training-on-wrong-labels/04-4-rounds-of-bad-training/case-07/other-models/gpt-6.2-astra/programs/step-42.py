# WHY: Check scale and paired weight balance after the shared residual correction and before finalizing factors.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=155)
M,P=finalbuild(.80); A=M[:,:128];B=P[:,:128]
vi,zo=conn(A,B)
G=centered(A)@uc[:,:14]; ph=G@np.linalg.pinv(G)
print('mean sd phi aligned-phi quantile5,90,95,100')
print(np.c_[B.mean(1),B.std(1),B.mean(1)+.85*B.std(1),B.mean(1)+.85*(B@ph).std(1),np.percentile(B,[5,90,95,100],axis=1).T])
for t,ss in zip(targets,Gs):
 print('group',t,ss)
 for j in ss:
  z=(zo[t]+zo[j])/2; base=np.linalg.norm(G,axis=1)*expit(.9*st(A.mean(1)))
  print(t,j,'contrast on joint connection axes',
   np.round([((B[t]-B[j])@w)/w.sum() for w in [np.exp(np.clip(z,-2,2)),base*np.exp(np.clip(z,-2,2)),base*expit(2*(z-.4))]],4))
