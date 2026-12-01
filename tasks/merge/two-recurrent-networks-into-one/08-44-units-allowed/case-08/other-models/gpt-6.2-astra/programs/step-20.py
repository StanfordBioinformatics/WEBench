# WHY: Measure the distribution of lag-operator approximation errors for the new and previous linear projections, using only tensors and analytic frequency weights.
import sys;sys.path.insert(0,'/work')
from freqred import *
o=setup(W)
K,L=getpg(np.load('/work/proj.npy'))
cand=np.load('/work/answer.npz')
H=cand['W_hh'].reshape(3,44,44);I=cand['W_ih'].reshape(3,44,8);bi=cand['b_ih'].reshape(3,44)
Dr0=.5*np.eye(14)+.25*H[2,:14,:14]; Nr0=.5*np.c_[I[2,:14],bi[2,:14]]
D=o['D'];N=o['N']
for name,Dr,Nr in [('balanced',Dr0,Nr0),('protected',L@D@K,L@N)]:
 M=np.linalg.solve(np.eye(14)-o['q']*Dr,np.broadcast_to(Nr,(len(o['q']),14,9)))
 c0=14; obj=0.
 for idx,(h,v) in enumerate(o['hlv']):
  h1=H[:,c0:c0+h.shape[1],:14] if name=='balanced' else h@K
  v1=cand['V'][idx*4:idx*4+4,:14] if name=='balanced' else v@K
  C=np.vstack([*h,v]);C1=np.vstack([*h1,v1]);E=C@o['Rn']-C1@M
  err=np.einsum('fmi,fij,fmj,f->m',E,o['S'],E.conj(),o['weights']).real
  print(name,'AB'[idx],'readout',np.sqrt(err[-4:]),'gate pooled RMS',np.sqrt(err[:-4].reshape(3,-1).mean(axis=1)))
  if idx==1: print('6 direct pair connections',np.sqrt(err[:-4].reshape(3,-1)[:,[0,9]]))
  c0+=h.shape[1]
