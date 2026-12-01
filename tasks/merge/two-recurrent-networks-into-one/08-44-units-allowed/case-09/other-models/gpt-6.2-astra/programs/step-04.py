# WHY: Quantify the joint affine filter's reachable and reachable/observable dimensions using only weights.
import sys
sys.path.insert(0,'/work')
from parts import *
from scipy.linalg import solve_discrete_lyapunov as lyap, eig
np.set_printoptions(precision=4,suppress=False,linewidth=180)
a,b=[parts(W,s) for s in 'AB']
F=block_diag(a['F'],b['F'])
G=np.vstack([d['G'][:,list(range(8))+[-1]] for d in (a,b)])
C=block_diag(a['C'], b['C'])
for name,source in [('A',a),('B',b),('joint',{'F':F,'G':G,'C':C})]:
 f=source['F']; g=source['G'][:,list(range(8))+[-1]]; c=source['C']
 k=lyap(f,g@g.T)
 o=lyap(f.T,c.T@c)
 e,u=np.linalg.eigh((k+k.T)/2)
 print(name, "ctrb svs",np.sqrt(e[::-1].clip(0))[:55])
 reach=u[:,::-1]*np.sqrt(e[::-1].clip(0))
 hsv=np.sqrt(np.linalg.eigvalsh(reach.T@o@reach)[::-1].clip(0))
 print("hankel svs",hsv[:55])
 vv,ll,rr=eig(f,left=True)
 print("strong eigenvalues and (||l.G|| ||C.r||/|l.r|) for single source, or just poles for joint")
 if name!='joint':
  strength=np.linalg.norm(ll.conj().T@g,axis=1)*np.linalg.norm(c@rr,axis=0)/np.abs(np.sum(ll.conj()*rr,axis=0))
  for j in np.argsort(strength)[::-1]:
   if strength[j]>1.e-6: print("%.4f%+.4fj: %.6g"%(vv[j].real,vv[j].imag,strength[j]),end="; ")
  print()
