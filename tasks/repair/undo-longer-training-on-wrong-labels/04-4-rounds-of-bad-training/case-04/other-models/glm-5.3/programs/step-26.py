# WHY: Validate the structural identification pipeline on synthetic data with known
# ground truth, then apply the identical fit to the real fc2 rows.
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=3, suppress=True, linewidth=200)
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB; AG=VA+[3]; BG=VB+[6]
ADAM=0.392
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])

def make_synthetic(lam=0.0, seed=1, kappa=1.0, d=128):
    r=np.random.default_rng(seed)
    GA=np.abs(r.standard_normal(d))*0.8; GA[r.random(d)<0.3]=0
    GB=np.abs(r.standard_normal(d))*0.8; GB[r.random(d)<0.3]=0
    base=np.abs(r.standard_normal(d))*0.5; base[r.random(d)<0.4]=0
    mu={}
    for c in range(12):
        g = GA if c in AG else (GB if c in BG else base)
        m_ = np.abs(g+r.standard_normal(d)*0.25)+0.02
        m_[r.random(d)<0.25]=0.0
        mu[c]=m_
    M=np.stack([mu[c] for c in range(12)]); mbar=M.mean(0)
    m=kappa*mbar; X=kappa*M-m[None,:]
    b0=r.standard_normal(12)*0.05
    a={v:0.25+0.2*r.random() for v in V}
    s3,s6=0.5+0.4*r.random(),0.3+0.3*r.random()
    e3,e6=0.05*r.random(),0.05*r.random()
    R1=X.copy()
    for v in V:
        gmean=M[AG].mean(0) if v in VA else M[BG].mean(0)
        nu=(1-lam)*M[v]+lam*gmean
        R1[v]=X[v]-kappa*a[v]*nu
    R1[3]=X[3]+kappa*s3*M[AG].mean(0)-e3*m
    R1[6]=X[6]+kappa*s6*M[BG].mean(0)-e6*m
    b1=b0.copy()
    for v in V: b1[v]=b0[v]-0.1*r.random()
    b1[3]=b0[3]+0.05; b1[6]=b0[6]+0.03
    return dict(M=M,m=m,X=X,R1=R1,b0=b0,b1=b1)

def solve_model(R1,p):
    av={v:p[2*i] for i,v in enumerate(V)}; bv={v:p[2*i+1] for i,v in enumerate(V)}
    if any(bv[v]>=0.98 for v in V): return None
    s3,e3,s6,e6=p[12],p[13],p[14],p[15]
    dv={v:1.0/(1.0-bv[v]) for v in V}
    PA=sum(R1[v]*dv[v] for v in VA); QA=sum(av[v]*dv[v] for v in VA)
    PB=sum(R1[v]*dv[v] for v in VB); QB=sum(av[v]*dv[v] for v in VB)
    SU=sum(R1[u] for u in U)
    d3=1.0+s3/4.0; d6=1.0+s6/4.0
    Num=SU+PA+PB+(R1[3]-(s3/4.0)*PA)/d3+(R1[6]-(s6/4.0)*PB)/d6
    Den=QA+QB-((s3/4.0)*QA+s3-e3)/d3-((s6/4.0)*QB+s6-e6)/d6
    if abs(Den)<1e-9: return None
    m=-Num/Den
    X=R1.copy()
    for v in V: X[v]=(R1[v]+av[v]*m)*dv[v]
    X[3]=(R1[3]-(s3/4.0)*(X[2]+X[8]+X[10])-(s3-e3)*m)/d3
    X[6]=(R1[6]-(s6/4.0)*(X[5]+X[9]+X[11])-(s6-e6)*m)/d6
    return m,X

def residuals(R1,b1,p,w_func=2.0):
    out=solve_model(R1,p)
    if out is None: return np.full(4000,1e3)
    m,X=out; mu=X+m[None,:]
    neg=np.minimum(mu,0).ravel()
    vn=np.concatenate([np.minimum(X[v]-R1[v],0) for v in V])
    over=np.concatenate([np.maximum(np.abs(np.array([R1[c]-X[c] if c in(3,6) else X[c]-R1[c] for c in V+[3,6]][i]))-ADAM,0) for i,c in enumerate(V+[3,6])])
    Ld=mu@R1.T+b1[None,:]; Ld2=Ld.copy(); Ld2[np.arange(12),mis]=-1e18
    fd=np.maximum(Ld2.max(1)-Ld[np.arange(12),mis],0)
    Lr=mu@X.T; Lr2=Lr.copy(); np.fill_diagonal(Lr2,-1e18)
    fr=np.maximum(Lr2.max(1)-Lr[np.arange(12),np.arange(12)],0)
    return np.concatenate([neg*3,vn*3,over*3,fd*w_func,fr*w_func])

def fit(R1,b1,starts=10,seed=5):
    r=np.random.default_rng(seed); best=None
    base=np.concatenate([np.repeat([[0.3,0.3]],6,axis=0).ravel(),[0.4,0.05,0.3,0.05]])
    lo=np.concatenate([np.full(12,0.005),[0.005]*4]); hi=np.concatenate([np.full(12,0.97),[4,1.5,4,1.5]])
    for s in range(starts):
        p0=np.clip(base*r.uniform(0.5,1.5,16),0.005,None)
        try:
            res=least_squares(lambda p: residuals(R1,b1,p),p0,bounds=(lo,hi),xtol=1e-10,ftol=1e-10)
        except Exception: continue
        if best is None or res.cost<best.cost: best=res
    return best

for lam in [0.0,0.3]:
    S=make_synthetic(lam=lam,seed=3)
    L=S['M']@S['X'].T+S['b0'][None,:]
    acc=(L.argmax(1)==np.arange(12)).mean()
    print(f"\n=== lam={lam} healthy acc {acc:.2f} ===")
    best=fit(S['R1'],S['b1'])
    m,X=solve_model(S['R1'],best.x)
    err=np.linalg.norm(X-S['X'],axis=1)/np.linalg.norm(S['X'],axis=1)
    print("fit cost %.4f | rel recovery err per class:"%best.cost, np.array2string(err,precision=3))
    r2=np.random.default_rng(11); accs={'H':[],'D':[],'R':[]}
    for c in range(12):
        for t in range(50):
            h=S['M'][c]+r2.standard_normal(128)*0.35
            accs['H'].append((h@S['X'].T+S['b0']).argmax()==c)
            accs['D'].append((h@S['R1'].T+S['b1']).argmax()==c)
            accs['R'].append((h@X.T+S['b1']).argmax()==c)
    print("noisy acc: healthy %.3f damaged %.3f repaired %.3f"%tuple(np.mean(accs[k]) for k in ['H','D','R']))
