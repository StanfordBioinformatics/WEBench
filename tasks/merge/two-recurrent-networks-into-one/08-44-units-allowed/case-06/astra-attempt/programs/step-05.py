# WHY: Construct three fixed analytic reductions from weights and public-law moments,
# then generate inputs for EXECUTE. No network is run and no behavioral data is fitted.
import numpy as np
import scipy.linalg as la
from pathlib import Path
W=np.load('/work/sources.npz')
J=np.load('/work/joint_linear.npz')
L,G,d,C,cov=[J[k] for k in ['L','G','d','C','cov']]
T0=J['T16']
a=T0.T@L@T0; b=T0.T@G; f=T0.T@d; c=C@T0
q=la.solve_discrete_lyapunov(a.T,c.T@c)
def law_cov(a,b):
    S=b@cov@b.T
    ak=np.eye(a.shape[0])
    lens=np.arange(8,49)
    for k in range(1,48):
        ak=ak@a
        rk=np.zeros((8,8))
        rk[:3,:3]=cov[:3,:3]*(np.maximum(lens-k,0).mean()/lens.mean())
        if k<=2:
            rk[6:,6:]=cov[6:,6:]*np.maximum(np.arange(1,4)-k,0).mean()/2
        cross=ak@b@rk@b.T
        S+=cross+cross.T
    return la.solve_discrete_lyapunov(a,S)
mean=la.solve(np.eye(16)-a,f)
Ps={
    'standard': la.solve_discrete_lyapunov(a,b@b.T+np.outer(f,f)),
    'marginal': la.solve_discrete_lyapunov(a,b@cov@b.T)+np.outer(mean,mean),
    'temporal': law_cov(a,b)+np.outer(mean,mean),
}
def roots(p):
    e,u=la.eigh((p+p.T)/2)
    return u*np.sqrt(np.maximum(e,0))
fq=roots(q)
for name,p in Ps.items():
    fp=roots(p)
    uu,ss,vh=la.svd(fq.T@fp)
    t=fp@vh[:15].T/np.sqrt(ss[:15])
    rr=(uu[:,:15].T@fq.T)/np.sqrt(ss[:15,None])
    T=T0@t; R=rr@T0.T
    ar=R@L@T; br=R@G; fr=R@d
    scale=1e-4
    H=44; nr=29
    net={'W_ih':np.zeros((3*H,8)), 'W_hh':np.zeros((3*H,H)),
         'b_ih':np.zeros(3*H), 'b_hh':np.zeros(3*H),
         'V':np.zeros((8,H)), 'c':np.concatenate([W['A_c'],W['B_c']])}
    ci=0; li=0
    for pi,prefix in enumerate(['A','B']):
        S=np.load('/work/structure_'+prefix+'.npz')
        core,rest=S['core'],S['rest']; nc=len(core); nl=len(rest)
        wi=W[prefix+'_W_ih'].reshape(3,64,8)
        wh=W[prefix+'_W_hh'].reshape(3,64,64)
        bi=W[prefix+'_b_ih'].reshape(3,64)
        bh=W[prefix+'_b_hh'].reshape(3,64)
        for gate in range(3):
            rows=gate*H+np.arange(ci,ci+nc)
            net['W_ih'][rows]=wi[gate,core]
            net['b_ih'][rows]=bi[gate,core]
            net['b_hh'][rows]=bh[gate,core]
            net['W_hh'][np.ix_(rows,np.arange(ci,ci+nc))]=wh[gate][np.ix_(core,core)]
            net['W_hh'][rows,nr:]=wh[gate][np.ix_(core,rest)]@T[li:li+nl]/scale
        net['V'][pi*4:pi*4+4,ci:ci+nc]=W[prefix+'_V'][:,core]
        net['V'][pi*4:pi*4+4,nr:]=W[prefix+'_V'][:,rest]@T[li:li+nl]/scale
        ci+=nc;li+=nl
    net['b_ih'][nr:H]=50
    net['b_ih'][H+nr:2*H]=-50
    net['W_ih'][2*H+nr:]=scale*br
    net['b_ih'][2*H+nr:]=scale*fr
    net['W_hh'][2*H+nr:,nr:]=ar
    np.savez('/work/'+name+'.npz',**net)
    np.savez('/work/projection_'+name+'.npz',T=T,R=R)
    # Linear transfer-error covariance is a weight-only diagnostic.
    ae=la.block_diag(a,ar);be=np.vstack([b,br]);fe=np.concatenate([f,fr])
    ce=np.hstack([c,-C@T])
    pe=law_cov(ae,be)
    me=la.solve(np.eye(31)-ae,fe)
    print(name,'HSVs',ss,'radius',max(abs(la.eigvals(ar))))
    print('linear weighted error RMS',np.sqrt(max(0,np.trace(ce@pe@ce.T))),
          'linear mean error norm',la.norm(ce@me),
          'max parameter',max(np.max(abs(v)) for v in net.values()))
# Law-conforming input generation only.
rng=np.random.default_rng(918273)
X=np.zeros((96,256,8),dtype=np.float64)
for x in X:
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            x[t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        x[:,ch]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))*rng.choice([-1,1])/64
            factor=rng.choice([1,-1,0],p=[.5,.25,.25])
            x[t:min(t+length,256),6]=amp
            x[t:min(t+length,256),7]=amp*factor
            t+=length
        else:
            t+=1
np.save('/work/inputs_all.npy',X)
for i in range(32):
    np.save(f'/work/input3_{i:02d}.npy',X[3*i:3*i+3])
# Provisional answer is the temporal-law projection, selected by design rather than tests.
Path('/work/answer.npz').write_bytes(Path('/work/temporal.npz').read_bytes())
