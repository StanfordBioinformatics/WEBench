# WHY: Measure label-role differences in the shapes of outgoing weight distributions conditioned on independent-column connectivity.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=160)
M,P=build(base_a=.0145,select_a=.019)
A=M[:,:128]; B=P[:,:128]; G=A@uc[:,:12]
H=np.c_[np.ones(128),G,A.mean(1)]
P0=H@np.linalg.pinv(H)
Y=B-B.mean(0)
zh=st((Y@P0-Y*np.diag(P0))/(1-np.diag(P0)))
Z=(B0@P0-B0*np.diag(P0))/(1-np.diag(P0))
grp=np.r_[src,targets,good]
print('label: means by 5 quantiles of LOO class connectivity, aligned SD, column residual SD')
for i in grp:
 ii=np.array_split(np.argsort(zh[i]),5)
 print(i,np.round([B0[i,k].mean() for k in ii],3), round((B0[i]@P0).std(),3),round((B0[i]-B0[i]@P0).std(),3))
print('source-recipient contrasts of repaired weights as fn of group ties (top-2 connection among siblings, including recipient)')
for t,ss in zip(targets,Gs):
 for i in ss:
  print(t,i,'gated-mean B gap for joint salient weights, and contrasts relative to average of all nonsiblings')
  wt=np.exp(.5*np.clip(zh[t]+zh[i],-4,4))
  print((B[t]-B[i])@wt/wt.sum(), (B0[t]-B0[i])@wt/wt.sum())
