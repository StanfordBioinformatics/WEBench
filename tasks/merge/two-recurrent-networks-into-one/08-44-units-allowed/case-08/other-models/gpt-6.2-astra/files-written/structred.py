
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
