# WHY: Compare merge-gradient weight directions under fixed weight-derived selectivity proxies, without computing network activations.
import numpy as np,itertools
from scipy.special import expit
z=np.load("/work/weights.npz"); v=z["fc1_w"]; w=z["fc2_w"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
m=v.mean(1)
def corr(a,b):
    a=a-a.mean();b=b-b.mean()
    return a@b/np.linalg.norm(a)/np.linalg.norm(b)
def resid(x,N):return x-N@np.linalg.lstsq(N,x,rcond=None)[0]
N=np.column_stack([np.ones(128),z["fc1_b"],np.linalg.norm(v,axis=1),np.linalg.norm(w,axis=0)])
for scale in [np.inf,.15,.08,.04,.02]:
    s=np.ones_like(w) if np.isinf(scale) else expit((w-w.mean(0))/scale)
    dirs={}
    for g in groups:
        for j in g:
            dirs[j]=sum(s[c]*(w[j]-w[c]) for c in g if c!=j)/3
    scores=[]
    for ch in itertools.product(*[[-1]+g for g in groups]):
        if ch==(-1,-1,-1):continue
        d=sum((dirs[j] for j in ch if j!=-1),start=np.zeros(128))
        scores.append((corr(m,d),corr(m,np.sign(d-d.mean())),ch))
    D=np.column_stack([dirs[j] for j in [1,4,8]])
    X=np.column_stack([N,D])
    beta=np.linalg.lstsq(X,m,rcond=None)[0]
    print("scale",scale,"best linear",sorted(scores,reverse=True)[:5])
    print("best sign",sorted(scores,key=lambda r:r[1],reverse=True)[:3])
    print("A1/B4/C8 coefficients with nuisance weight statistics",beta[-3:])
    for ch in [(1,-1,8),(1,4,8)]:
        print("candidate",ch,next(r[:2] for r in scores if r[2]==ch))
