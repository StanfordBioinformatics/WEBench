# WHY: Fix the interval-arithmetic bug (vectorized conditional) and probe magnitudes plus points around x=0.
import numpy as np

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
net = {N: dict(W1=np.asarray(W[N+'_W1']),b1=np.asarray(W[N+'_b1']),
               W2=np.asarray(W[N+'_W2']),b2=np.asarray(W[N+'_b2']),
               W3=np.asarray(W[N+'_W3']),b3=np.asarray(W[N+'_b3']),
               W4=np.asarray(W[N+'_W4']),b4=np.asarray(W[N+'_b4'])) for N in ['A','B']}

def affine_ub_lb(W,b,lo,hi):
    ub=b+np.where(W>0,W*hi,W*lo).sum(axis=1)
    lb=b+np.where(W>0,W*lo,W*hi).sum(axis=1)
    return lb,ub

def interval_forward(N, xlo, xhi):
    n=net[N]
    xlo=np.full(16,xlo); xhi=np.full(16,xhi)
    W1=n['W1']
    pre1hi = (np.where(W1>0,W1*xhi,W1*xlo)).sum(axis=1)+n['b1']
    pre1lo = (np.where(W1>0,W1*xlo,W1*xhi)).sum(axis=1)+n['b1']
    h1lo=np.maximum(pre1lo,0); h1hi=np.maximum(pre1hi,0)
    p2lo,p2hi=affine_ub_lb(n['W2'],n['b2'],h1lo,h1hi)
    h2lo=np.maximum(p2lo,0); h2hi=np.maximum(p2hi,0)
    p3lo,p3hi=affine_ub_lb(n['W3'],n['b3'],h2lo,h2hi)
    h3lo=np.maximum(p3lo,0); h3hi=np.maximum(p3hi,0)
    ylo,yhi=affine_ub_lb(n['W4'],n['b4'],h3lo,h3hi)
    return dict(p2=(p2lo,p2hi),h2=(h2lo,h2hi),p3=(p3lo,p3hi),h3=(h3lo,h3hi),y=(float(ylo[0]),float(yhi[0])))

for r in [0.0, 1e-3, 0.1, 1.0]:
    for N in ['A','B']:
        R=interval_forward(N,-r,r)
        print(f"r={r} net {N}: max|pre2|ub={np.abs(R['p2'][1]).max():.3e} maxh2ub={R['h2'][1].max():.3e} max|pre3|ub={np.abs(R['p3'][1]).max():.3e} maxh3ub={R['h3'][1].max():.3e} y in {R['y']}")

# float error estimate for y at r=0.1: eps * sum_j |W4_j| * h3ub_j  (upper bound on accumulated rounding)
R=interval_forward('A',-0.1,0.1)
err = 2.2e-16*float((np.abs(net['A']['W4'])*R['h3'][1]).sum())
print('rough float-error bound for y at r=0.1:', err)

rng=np.random.default_rng(1)
dirs={}
dirs['e0']=np.eye(16)[0]
dirs['ones']=np.ones(16)/4.0
r1=rng.uniform(-1,1,16); r1/=np.linalg.norm(r1)
dirs['r1']=r1
r2=rng.uniform(-1,1,16); r2/=np.linalg.norm(r2)
dirs['r2']=r2
pts=[]
names=[]
for name,d in dirs.items():
    for t in [1e-3,1e-2,0.1,0.5]:
        pts.append(t*d); names.append((name,t))
pts.append(np.zeros(16)); names.append(('zero',0))
pts.append(np.full(16,0.5)); names.append(('half',0))
pts.append(np.full(16,-0.5)); names.append(('mhalf',0))
pts.append(np.array([0.001]*8+[-0.001]*8)); names.append(('mix',0))
pts=pts[:16]; names=names[:16]
np.save('/work/probe1.npy', np.array(pts))
print('probe count',len(pts))
for nm,p in zip(names,pts): print(nm, np.round(p,4))
