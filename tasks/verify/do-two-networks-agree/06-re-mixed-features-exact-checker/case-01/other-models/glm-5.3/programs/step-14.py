# WHY: At x=0 the outputs differ by 0.0235 while at all other probed points they agree to ~1e-11. Estimate intermediate magnitude bounds (interval arithmetic over sub-boxes) to check whether 0.0235 could be float rounding, and prepare probe points around x=0 to map the difference region.
import numpy as np

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
net = {N: dict(W1=np.asarray(W[N+'_W1']),b1=np.asarray(W[N+'_b1']),
               W2=np.asarray(W[N+'_W2']),b2=np.asarray(W[N+'_b2']),
               W3=np.asarray(W[N+'_W3']),b3=np.asarray(W[N+'_b3']),
               W4=np.asarray(W[N+'_W4']),b4=np.asarray(W[N+'_b4'])) for N in ['A','B']}

def interval_forward(N, xlo, xhi):
    n=net[N]
    # x interval
    xlo=np.full(16,xlo); xhi=np.full(16,xhi)
    pre1 = np.array([n['W1'][:,j]*(xhi[j] if n['W1'][:,j]>0 else xlo[j]) for j in range(16)]).sum(axis=0)+n['b1']  # upper
    pre1lo = np.array([n['W1'][:,j]*(xlo[j] if n['W1'][:,j]>0 else xhi[j]) for j in range(16)]).sum(axis=0)+n['b1']
    h1lo=np.maximum(pre1lo,0); h1hi=np.maximum(pre1,0)
    def affine(W,b,lo,hi):
        ub=b+np.where(W>0,W*hi,W*lo).sum(axis=1)
        lb=b+np.where(W>0,W*lo,W*hi).sum(axis=1)
        return lb,ub
    p2lo,p2hi=affine(n['W2'],n['b2'],h1lo,h1hi)
    h2lo=np.maximum(p2lo,0); h2hi=np.maximum(p2hi,0)
    p3lo,p3hi=affine(n['W3'],n['b3'],h2lo,h2hi)
    h3lo=np.maximum(p3lo,0); h3hi=np.maximum(p3hi,0)
    ylo,yhi=affine(n['W4'],n['b4'],h3lo,h3hi)
    return dict(h1=(h1lo,h1hi),p2=(p2lo,p2hi),h2=(h2lo,h2hi),p3=(p3lo,p3hi),h3=(h3lo,h3hi),y=(float(ylo[0]),float(yhi[0])))

for r in [0.0, 1e-3, 0.1, 1.0]:
    for N in ['A','B']:
        R=interval_forward(N,-r,r)
        print(f"r={r} net {N}: max|pre2|ub={np.abs(R['p2'][1]).max():.3e} max h2 ub={R['h2'][1].max():.3e} max|pre3|ub={np.abs(R['p3'][1]).max():.3e} max h3 ub={R['h3'][1].max():.3e} y in {R['y']}")
        if N=='A':
            # float error estimate for y: eps * sum |W4| * h3ub
            s4 = float(np.abs(net['A']['W4']).sum())
            print(f"   sum|W4| = {s4:.3e}, eps*sum|h3|*|W4| approx {2.2e-16*np.abs(net['A']['W4']).dot(R['h3'][1]):.3e}")

# Probe points around 0
rng=np.random.default_rng(1)
dirs={}
dirs['e0']=np.eye(16)[0]
dirs['ones']=np.ones(16)/4.0
dirs['r1']=rng.uniform(-1,1,16); dirs['r1']/=np.linalg.norm(dirs['r1'])
dirs['r2']=rng.uniform(-1,1,16); dirs['r2']/=np.linalg.norm(dirs['r2'])
pts=[]
for name,d in dirs.items():
    for t in [1e-3,1e-2,0.1,0.5]:
        pts.append(t*d)
pts.append(np.zeros(16))
pts.append(-np.ones(16)*0.5)
pts.append(np.ones(16)*0.5)
pts.append(np.array([0.001]*8+[-0.001]*8))
pts = pts[:16]
np.save('/work/probe1.npy', np.array(pts))
print('probe points', len(pts))
for p in pts: print(np.round(p,4))
