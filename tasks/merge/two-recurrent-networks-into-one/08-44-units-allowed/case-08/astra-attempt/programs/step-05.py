# WHY: Analyze weight-only reduction criteria and generate public-law inputs without evaluating any network.
import numpy as np, scipy.linalg as la
d=np.load('/work/sources.npz');ix=np.load('/work/indices.npz')
s=np.load('/work/linear_systems.npz'); sh=np.load('/work/shared_linear.npz')
M,U,b,Q=[sh[k] for k in ['M','U','b','Q']]
C=la.block_diag(s['A_O'],s['B_O'])@Q
def sqr(P):
    v,u=la.eigh((P+P.T)/2);return u*np.sqrt(np.maximum(v,0))
P=la.solve_discrete_lyapunov(M,np.column_stack([U,b])@np.column_stack([U,b]).T)
R=la.solve_discrete_lyapunov(M.T,C.T@C)
L=sqr(P);J=sqr(R)
u,sv,vh=la.svd(J.T@L)
T=L@vh.T@np.diag(1/np.sqrt(sv))
Ti=np.diag(1/np.sqrt(sv))@u.T@J.T
print('joint Hankel singular values',sv)
print('balanced inverse residual',la.norm(Ti@T-np.eye(15)))
print('joint output-only singular values',la.svdvals(la.block_diag(d['A_V'][:,ix['A_lin']],d['B_V'][:,ix['B_lin']])@Q))
mb=Ti@M@T
print('balanced bottom state diagonal',mb[-1,-1],'off diagonal row/column norms',la.norm(mb[-1,:-1]),la.norm(mb[:-1,-1]))
print('smallest state gate/output coupling norms',[(la.norm((C@T)[a:z,-1])) for a,z in [(0,16),(16,32),(32,48),(48,52),(52,66),(66,80),(80,94),(94,98)]])
print('full reachable poles',np.sort_complex(la.eigvals(M)))
# Analytic one-step input covariance, including pulse-channel correlation.
var_control=np.mean((np.arange(-64,65)/64)**2)
var_random=np.mean(np.arange(16,65)*(np.arange(16,65)+1)/(3*64**2))
pulse_fraction=2/(23+2)
var_pulse=pulse_fraction*np.mean((np.arange(32,65)/64)**2)
Sigma=np.diag([var_control]*3+[var_random]*3+[var_pulse,.75*var_pulse])
Sigma[6,7]=Sigma[7,6]=.25*var_pulse
print('input covariance',Sigma)
# Stationary controllability with analytic colored-control autocorrelation.
F=U@Sigma@U.T
power=np.eye(15)
for lag in range(1,49):
    power=power@M
    rho=np.maximum(np.arange(8,49)-lag,0).mean()/28
    Rlag=np.zeros((8,8));Rlag[:3,:3]=np.eye(3)*var_control*rho
    # Pulse correlation: surviving pulses have the same signed amplitude.
    pr=np.maximum(np.arange(1,4)-lag,0).mean()/2
    Rlag[6:,6:]=Sigma[6:,6:]*pr
    A=power@U@Rlag@U.T
    F+=A+A.T
Pcol=la.solve_discrete_lyapunov(M,F)
mean=la.solve(np.eye(15)-M,b)
Pcol+=np.outer(mean,mean)
print('stationary mean coordinate norm',la.norm(mean))
print('colored-state covariance eig',la.eigvalsh(Pcol))
np.savez('/work/reduction_stats.npz',C=C,P=P,Pcol=Pcol,R=R,Sigma=Sigma,T=T,Ti=Ti,hsv=sv)
rng=np.random.default_rng(176419)
x=np.zeros((64,256,8),dtype=np.float64)
for seq in x:
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            seq[t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65));seq[:,ch]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4));a=int(rng.integers(32,65))/64
            if rng.random()<.5:a=-a
            k=rng.choice([1,-1,0],p=[.5,.25,.25])
            seq[t:min(t+length,256),6]=a
            seq[t:min(t+length,256),7]=a*k
            t+=length
        else:t+=1
np.save('/work/inputs64.npy',x)
for start in range(0,64,4):
    np.save(f'/work/inputs_{start:02d}.npy',x[start:start+4])
np.save('/work/inputs8.npy',x[:8])
