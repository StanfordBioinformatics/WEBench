# WHY: Analyze controllable and observable ranks from weights and factorize gate/readout couplings to the shared linear subspace.
import sys;sys.path.insert(0,'/work')
from structred import *
np.set_printoptions(precision=4,suppress=True,linewidth=160)
a,b,U,D,N=struct(W)
ds,R=la.eig(D)
print('D poles',ds)
print('sqrt controllability w/o bias',np.sqrt(np.maximum(la.eigvalsh(dlyap(D,N[:,:8]@N[:,:8].T)),0)))
s=la.solve(R,N)
print('mode input norms & affine',np.c_[la.norm(s[:,:8],axis=1),abs(s[:,8])])
Y=domain_gram(D,N)
print('sqrt domain controllable',np.sqrt(la.eigvalsh(Y)))
for p,u in [(a,U[:len(a['lin'])]),(b,U[len(a['lin']):])]:
 dy,li=p['dyn'],p['lin']
 hl=p['H'][:,dy][:,:,li]@u
 vv=p['V'][:,li]@u
 print(p['j'],'gain of linear connection blocks')
 for name,rows in [('R',hl[0]),('Z',hl[1]),('C',hl[2]),('V',vv),('all',np.vstack([*hl,vv]))]:
  print(name,la.svdvals(rows),'\n  scaled by domain gram',la.svdvals(rows@sqrtpsd(Y)))
 q=np.vstack([*hl,vv])
 print('sqrt modal observation',la.norm(q@R,axis=0))
 print('dyn candidate HH spectrum',la.eigvals(p['H'][2,dy][:,dy]))
 print('dyn candidate HH sv',la.svdvals(p['H'][2,dy][:,dy]))
 print('reset/update mean couplings to nl',np.mean(np.linalg.norm(hl,axis=2),axis=1))
