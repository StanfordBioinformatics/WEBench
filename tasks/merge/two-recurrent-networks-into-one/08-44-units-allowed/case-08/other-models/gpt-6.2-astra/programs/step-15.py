# WHY: Characterize high-gain candidate recurrent modes and the residual linear-operator error at their gate connections, analytically from weights.
import sys;sys.path.insert(0,'/work')
from structred import *
np.set_printoptions(precision=3,suppress=True,linewidth=170)
a,b,U,D,N=struct(W)
cand=dict(np.load('/work/answer.npz'))
Wh=cand['W_hh'].reshape(3,44,44);Wi=cand['W_ih'].reshape(3,44,8)
print('first14 input max',abs(Wi[:,:14]).max(axis=(1,2)),'lin gate bias range',[(cand['b_ih'].reshape(3,44)[i,:14].min(),cand['b_ih'].reshape(3,44)[i,:14].max()) for i in range(3)])
Dc=.5*np.eye(14)+.25*Wh[2,:14,:14]; Nc=.5*np.column_stack((Wi[2,:14],cand['b_ih'].reshape(3,44)[2,:14]))
Dd=la.block_diag(D,Dc);Nd=np.vstack([N,Nc])
Cov=domain_gram(Dd,Nd)
off=la.solve(np.eye(len(Dd))-Dd,Nd[:,-1])
for p,u,d0 in [(a,U[:48],14),(b,U[48:],30)]:
 dy,li=p['dyn'],p['lin']
 hd=p['H'][:,dy][:,:,dy]; hl=p['H'][:,dy][:,:,li]@u
 vals,lft,rt=la.eig(hd[2],left=True,right=True)
 print(p['j'],'large positive candidate recurrence modes')
 for i in np.where((vals.real>1)&(abs(vals.imag)<1e-9))[0]:
  print(vals[i],'left',lft[:,i].real,'right',rt[:,i].real)
 print('strg apparent diag',np.diag(hd[2]))
 if p is b: print(hd[2])
 E=np.concatenate([hl,-Wh[:,d0:d0+len(dy),:14]],axis=2)
 print('truncation residual weighted norms of aff lag operators on dynamic rows (r,z,n); rows are units')
 print(np.sqrt(np.sum((E@Cov)*E,axis=2)+(E@off)**2).T)
 print('share lin: w_hn diag',np.max(abs(p['H'][2,li][:,li])),'z/r ranges',[(p[k].min(),p[k].max()) for k in ['z','r']])
