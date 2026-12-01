# WHY: Convert the optimized weight-only factors to a 44-unit GRU and verify gate routing, numerical ranges, and spectral weight residuals.
import sys,shutil;sys.path.insert(0,'/work')
from operred import *
o=makeop(W,512);Z=np.load('/work/zopt.npy')
M,vals=ocalc(Z,o,details=True,grad=False)
I=np.zeros((3,44,8));H=np.zeros((3,44,44));bi=np.zeros((3,44));bh=bi.copy()
V=np.zeros((8,44));c=np.r_[o['a']['c'],o['b']['c']]
sz=1e-4
I[2,:14]=2*sz*Z[:,14:22];bi[2,:14]=2*sz*Z[:,22]
H[2,:14,:14]=4*(Z[:,:14]-.5*np.eye(14))
start=14
Fr=np.linalg.solve(np.eye(14)-o['q']*Z[:,:14],np.broadcast_to(Z[:,14:],(len(o['f']),14,9)))
I9=np.broadcast_to(np.eye(9),(len(o['q']),9,9))
for j,(p,(h,v)) in enumerate(zip([o['a'],o['b']],o['hlv'])):
 dy=p['dyn'];d=slice(start,start+len(dy));out=slice(j*4,j*4+4)
 I[:,d]=p['I'][:,dy];bi[:,d]=p['bi'][:,dy];bh[:,d]=p['bh'][:,dy]
 H[:,d,d]=p['H'][:,dy][:,:,dy]
 for t in range(3):
  g=int(t==2)
  H[t,d,:14]=h[t]@M[g][:,:14]/sz
  if t==2:
   bh[t,d]+=h[t]@M[g][:,14]
  else:
   I[t,d]+=h[t]@M[g][:,14:22]
   bi[t,d]+=h[t]@M[g][:,22]
 V[out,d]=p['V'][:,dy]
 V[out,:14]=v@M[2][:,:14]/sz;c[out]+=v@M[2][:,14]
 start+=len(dy)
 for g,X in enumerate((np.vstack(h[:2]),h[2],v)):
  qd=o['q'] if g!=2 else np.ones_like(o['q'])
  E=X@(qd*o['Rn']-M[g]@np.concatenate([qd*Fr,I9 if g==0 else I9[:,-1:]],axis=1))
  resid=np.sqrt(np.einsum('fij,fjk,fik,f->i',E,o['S'],E.conj(),o['weights']).real)
  print(p['j'],['r/z','n','readout'][g],'matrix residual, pooled RMS',np.sqrt(np.mean(resid**2)))
  if j==1 and g<2:print('  B compact mode rows',resid.reshape(-1,len(dy))[:,[0,9]])
w=dict(W_ih=I.reshape(132,8),W_hh=H.reshape(132,44),b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
print('maximum entry magnitude',max(abs(v).max() for v in w.values()))
shutil.copy('/work/answer.npz','/work/balanced.npz')
np.savez('/work/answer.npz',**w)
