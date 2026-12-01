# WHY: Refine the reduced weight matrices against the analytic gate-weighted matrix norm, excluding unstable steps and using no EXECUTE data.
import sys;sys.path.insert(0,'/work')
from operred import *
o=makeop(W,512)
K,L=getpg(np.load('/work/proj.npy'))
Z=np.column_stack([L@o['D']@K,L@o['N']])
lam=1e-4
for it in range(60):
 val,g,H=ocalc(Z,o,hessian=True)
 d=H.diagonal()
 sc=np.sqrt(np.maximum(d,d.max()*1e-10))
 Hsc=(H/sc[:,None])/sc; s,U=la.eigh(Hsc)
 b=U.T@(g.ravel()/sc)
 for trial in range(20):
  st=-(U@(b/(np.maximum(s,0)+lam)))/sc
  z1=Z+st.reshape(Z.shape);rad=max(abs(la.eigvals(z1[:,:14])))
  v1=ocalc(z1,o,grad=False)[0] if rad<.999 else float('inf')
  pred=-2*g.ravel()@st-st@H@st
  if v1<val:
   Z=z1
   if (val-v1)>.5*pred:lam=max(1e-11,lam*.4)
   elif (val-v1)<.1*pred:lam*=3
   break
  lam*=6
 else: break
 if it%5==0 or it==59: print(it,'cost',v1,'rad',rad,'damping',lam)
 if abs(val-v1)<1e-11:break
np.save('/work/zopt.npy',Z)
print('ending at iteration',it,'term norms',ocalc(Z,o,details=True,grad=False)[1],'max scale',np.max(abs(Z)))
