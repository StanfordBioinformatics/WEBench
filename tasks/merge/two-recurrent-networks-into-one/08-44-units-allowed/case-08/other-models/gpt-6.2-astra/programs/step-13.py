# WHY: Inspect both dynamic heads' weight patterns, biases, and graph connectivity for a weight-based reduction mechanism.
import sys;sys.path.insert(0,'/work')
from structred import *
np.set_printoptions(precision=3,suppress=True,linewidth=180)
a,b,U,D,N=struct(W)
for p,u in [(a,U[:len(a['lin'])]),(b,U[len(a['lin']):])]:
 j,dy,li=p['j'],p['dyn'],p['lin']
 Hd=p['H'][:,dy][:,:,dy]
 Hl=p['H'][:,dy][:,:,li]@u
 V=p['V'][:,dy]
 print(j,'dynamic indices',dy)
 print('norms by dynamic unit (per-gate I; Hdyn-in; Hdyn-out; Hlin; V) and biases')
 print(np.c_[np.linalg.norm(p['I'][:,dy],axis=2).T,
     np.linalg.norm(Hd,axis=2).T,np.linalg.norm(Hd,axis=1).T,
     np.linalg.norm(Hl,axis=2).T, np.linalg.norm(V,axis=0),
     (p['bi'][:2,dy]+p['bh'][:2,dy]).T,p['bi'][2,dy],p['bh'][2,dy]])
 for i in range(3):
    print('gate',i,'Hd range',np.min(Hd[i]),np.max(Hd[i]),'nonzeros',np.count_nonzero(Hd[i],axis=1),'diag',np.diag(Hd[i]))
 print('V',V)
 print('I[2,dyn]',p['I'][2,dy])
