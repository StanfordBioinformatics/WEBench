# WHY: Compute reduction spectra with the input law's theoretical covariances and inspect the readout/nonlinear blocks' scales.
from pathlib import Path
s='''
from parts import *
from scipy.linalg import block_diag, solve_discrete_lyapunov as dlyap
def sym(M): return (M+M.T)/2
def sqrtpsd(M,rank=None):
 d,v=la.eigh(sym(M))
 if rank is not None: v=v[:,-rank:];d=d[-rank:]
 return v*np.sqrt(np.maximum(0,d))
def struct(W):
 a,b=[parts(W,j) for j in 'AB']
 G=block_diag(a['G'],b['G']);P=np.vstack((a['P'],b['P']))
 # Orthonormal basis for joint weight controllability space
 S=sqrtpsd(dlyap(G,P@P.T),15)
 U=la.qr(S,mode='economic')[0]
 D=U.T@G@U;N=U.T@P
 return a,b,U,D,N
def Rs(k):
 # exact stationary lag-k covariance of the eight stochastic channels
 C=np.zeros((8,8))
 L=np.arange(8,49)
 C[:3,:3]=np.eye(3)*np.mean((np.arange(-64,65)/64)**2)*np.mean(np.maximum(L-k,0))/np.mean(L)
 amps=np.arange(16,65)
 if k==0: C[3:6,3:6]=np.eye(3)*np.mean(amps*(amps+1)/(3*64**2))
 C[6:,6:]=np.array([[1,.25],[.25,.75]])*np.mean((np.arange(32,65)/64)**2)*np.mean(np.maximum(np.arange(1,4)-k,0))/(23+2)
 return C
def domain_gram(D,N):
 # controllability Gramian with colored input, via sum of lag terms in the driving covariance, without sample paths
 Nx=N[:,:8]; L=Nx@Rs(0)@Nx.T; A=np.eye(len(D))
 for k in range(1,48):
  A=A@D
  cross=A@Nx@Rs(k)@Nx.T
  L+=cross+cross.T
 return sym(dlyap(D,L))
'''
Path('/work/structred.py').write_text(s)
import sys;sys.path.insert(0,'/work')
from structred import *
np.set_printoptions(precision=4,suppress=True,linewidth=180)
a,b,U,D,N=struct(W)
X=domain_gram(D,N)
# affine input deserves separate weight: use fixed-point offset and its decaying transient (exact for the linear part).
off=la.solve(np.eye(15)-D,N[:,-1])
Xbias=np.outer(off,off)
Y=X+Xbias+dlyap(D,Xbias)/256
Qs=[]
for j,p,u in [('A',a,U[:48]),('B',b,U[48:])]:
 print(j)
 dyn=p['dyn'];lin=p['lin'];Q=p['Q']; V=p['V'];H=p['H']
 print('lin coordinate std ranges',np.sqrt(np.diag(u@X@u.T)).min(),np.sqrt(np.diag(u@X@u.T)).max(),'max offset',np.max(np.abs(u@off)))
 print('dyn V norms',la.norm(V[:,dyn],axis=0))
 print('dyn Hdd col norms',la.norm(H[:,dyn][:,:,dyn].reshape(-1,len(dyn)),axis=0))
 print('V lin scales',np.sqrt(np.diag(V[:,lin]@u@X@u.T@V[:,lin].T)))
 for key,mat in [('dyn inputs',H[:,dyn][:,:,lin]),('dyn I',p['I'][:,dyn])]:
  if key=='dyn inputs': mat=mat@u@sqrtpsd(X)
  print(key,'row RMS',la.norm(mat,axis=2).mean(axis=1))
 Qs.append(Q@u)
Q=np.vstack(Qs)
for QQ in (Q, np.vstack((Qs[0][-4:],Qs[1][-4:])),np.vstack([np.vstack((q[:-4]*0.1,q[-4:])) for q in Qs])):
 O=dlyap(D.T,QQ.T@QQ)
 S=sqrtpsd(Y)
 print('svs, domain weighted HSV',np.sqrt(la.eigvalsh(S.T@O@S)[::-1]))
print('reach Gram relative scales',np.sqrt(la.eigvalsh(Y)[::-1]/np.max(la.eigvalsh(Y))))
