# WHY: Improve the analytic error margin, bound float64 propagation, and prepare inputs for EXECUTE only.
import numpy as np
from itertools import product
from scipy.optimize import linprog
s=np.load('/work/source_arrays.npz')
a=np.load('/work/algebra.npz')
t={k:v.copy() for k,v in np.load('/work/answer.npz').items()}
b={k:v.copy() for k,v in np.load('/work/construction_bounds.npz').items()}
old_eps=float(b['eps']); eps=2.0**-40
t['A2']*=eps/old_eps
t['b2']*=eps/old_eps
t['A4']*=old_eps/eps
np.savez('/work/answer.npz',**t)

S2,S4,Sl=b['S2'],b['S4'],b['Sl']
R3,D2,D3=a['R3'],a['D2'],a['D3']
B2=np.maximum(np.abs(a['pl2']),np.abs(a['pu2']))
B3=np.maximum(np.abs(a['pl3']),np.abs(a['pu3']))
Clin=.5*R3@D2
Olin=.5*s['src_V']@D3
def bounds(M,c,lo,hi):
    P,N=np.maximum(M,0),np.minimum(M,0)
    return P@lo+N@hi+c,P@hi+N@lo+c
ll,lu=bounds(Clin,a['d3'],a['pl2'],a['pu2'])
ol,ou=bounds(Olin,np.zeros(2),a['pl3'],a['pu3'])
Bout=np.maximum(np.abs(ol),np.abs(ou))
b['eps']=np.array(eps)
b['p2err']=2*S2*eps**2*(1+eps)
b['p3err']=np.abs(R3)@np.abs(D2)@b['p2err']
b['yerr']=np.abs(s['src_V'])@np.abs(D3)@b['p3err']
# Also bound Snake distortion without using cancellation between its two layers.
coarse_p2err=S2*eps*(1+(1+eps)**2)
coarse_yerr=np.abs(s['src_V'])@np.abs(D3)@np.abs(R3)@np.abs(D2)@coarse_p2err
b['z2bound']=np.zeros(11)
b['z2bound'][:9]=eps*B2/S2
b['g2bound']=b['z2bound']+b['z2bound']**2
b['z3bound']=b['g2bound']
b['g3bound']=b['z3bound']+b['z3bound']**2
b['g4bound']=np.concatenate((
    (B2+b['p2err'])/S4,
    .5+(np.maximum(np.abs(ll),np.abs(lu))+np.abs(Clin)@b['p2err'])/Sl))
b['g5bound']=np.zeros(11)
b['g5bound'][:6]=B3+b['p3err']
b['g5bound'][6:8]=b['shift']+Bout+np.abs(Olin)@b['p3err']
np.savez('/work/construction_bounds.npz',**b)

# Standard floating-point propagation: gamma bounds for affine maps.
# The Snake arithmetic allowance assumes ordinary near-ulp float64 sine.
u=2.0**-53
def gamma(n): return n*u/(1-n*u)
def affine_round(M,c,inbound,inerr):
    return np.abs(M)@inerr+gamma(M.shape[1]+2)*(np.abs(M)@(inbound+inerr)+np.abs(c))
inbound=np.maximum(np.abs(s['box_lo']),np.abs(s['box_hi']))
srcerr=np.zeros(5)
for k in (1,2,3):
    srcerr=affine_round(s[f'src_W{k}'],s[f'src_b{k}'],inbound,srcerr)
    inbound=np.maximum(a[f'zu{k}'],0)
srcerr=affine_round(s['src_V'],s['src_c'],inbound,srcerr)

inbound=np.maximum(np.abs(s['box_lo']),np.abs(s['box_hi']))
tgterr=np.zeros(5)
triangle_rounding=[]
for k in range(1,6):
    zerr=affine_round(t[f'A{k}'],t[f'b{k}'],inbound,tgterr)
    if k in (2,3):
        zbound=b[f'z{k}bound']
        zb=zbound+zerr
        tgterr=(1+2*zb)*zerr+8*u*(zb+zb**2)
    else:
        tgterr=zerr
        if k in (1,4):
            triangle_rounding.append(float(np.max(zerr)))
    inbound=b[f'g{k}bound']
tgterr=affine_round(t['V'],t['c'],inbound,tgterr)
print("Largest weight:",max(np.max(np.abs(v)) for v in t.values()))
print("Non-cancelling real-arithmetic distortion bound:",coarse_yerr)
print("Source rounding estimate:",srcerr)
print("Target rounding estimate:",tgterr)
print("Combined conservative absolute-error estimate:",coarse_yerr+srcerr+tgterr)
print("Triangle preactivation roundoff estimates:",triangle_rounding)
assert np.max(coarse_yerr+srcerr+tgterr)<1e-7
assert max(np.max(np.abs(v)) for v in t.values())<=1e15

# Prepare points, but do not compute any network outputs or activations here.
lo,hi=s['box_lo'],s['box_hi']
corners=np.array(list(product(*zip(lo,hi))),dtype=np.float64)
rng=np.random.default_rng(217)
interior=rng.uniform(lo,hi,size=(16,5))
witnesses=[]; near=[]
for row,bias,lower,upper in zip(a['R1'],a['d1'],a['pl1'],a['pu1']):
    if lower<=0<=upper:
        sol=linprog(np.zeros(5),A_eq=row[None,:],b_eq=[-bias],
                    bounds=list(zip(lo,hi)),method='highs')
        assert sol.success
        witnesses.append(sol.x)
        near.append(np.clip(sol.x+1e-10*row/max(np.max(np.abs(row)),1),lo,hi))
assert len(witnesses)==7
witnesses.append((lo+hi)/2)
near.append(np.clip((lo+hi)/2+1e-10,lo,hi))
inputs=np.vstack((corners,interior,witnesses,near))
assert inputs.shape==(64,5)
assert np.all(inputs>=lo) and np.all(inputs<=hi)
np.save('/work/verification_inputs.npy',inputs)
for i in range(8):
    np.save(f'/work/verify_{i:02d}.npy',inputs[8*i:8*i+8])
print("Prepared 64 verification inputs in eight batches; no network was run.")
