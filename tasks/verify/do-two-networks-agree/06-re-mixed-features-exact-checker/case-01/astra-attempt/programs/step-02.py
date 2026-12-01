# WHY: Construct and test an exact symbolic equivalence certificate over the full box,
# without evaluating either network at any input.
from pathlib import Path
code = r'''
import numpy as np
import math, pickle, time
from functools import reduce

def dyadic(a):
    a = np.asarray(a)
    ratios = [float(v).as_integer_ratio() for v in a.flat]
    q = max(d.bit_length()-1 for n,d in ratios)
    vals = [n << (q-(d.bit_length()-1)) for n,d in ratios]
    return np.array(vals, dtype=object).reshape(a.shape), q

def affine(W, b, H, p):
    wi, wq = dyadic(W)
    bi, bq = dyadic(b)
    q = max(wq+p,bq)
    Z = (wi @ H) * (1 << (q-wq-p))
    Z[:,0] += bi * (1 << (q-bq))
    return Z, q

def bounds(row, uppers):
    lo = hi = int(row[0])
    rad = sum(abs(int(c)) for c in row[1:17])
    lo -= rad
    hi += rad
    for c,u in zip(row[17:],uppers):
        if c < 0:
            lo += int(c)*u
        elif c > 0:
            hi += int(c)*u
    return lo,hi

def run(W):
    t0=time.time()
    H0=np.zeros((16,17),dtype=object)
    for i in range(16): H0[i,i+1]=1
    H={'A':H0.copy(),'B':H0.copy()}
    p={'A':0,'B':0}
    kinds={N:np.zeros((3,256)) for N in 'AB'}
    groups={N:np.zeros((3,256)) for N in 'AB'}
    scales={N:np.ones((3,256)) for N in 'AB'}
    uppers=[]
    hist=[]
    for layer in range(1,4):
        Z={}; qs={}
        for N in 'AB':
            Z[N],qs[N]=affine(W[f'{N}_W{layer}'],W[f'{N}_b{layer}'],H[N],p[N])
        keys={}
        newuppers=[]
        nums={N:[None]*256 for N in 'AB'}
        extrema={}
        for N in 'AB':
            extrema[N]=[]
            for i in range(256):
                row=Z[N][i]
                lo,hi=bounds(row,uppers)
                extrema[N].append((lo,hi))
                if hi<=0:
                    kind=0
                elif lo>=0:
                    kind=1
                else:
                    kind=2
                    gcd=reduce(math.gcd,(abs(int(v)) for v in row))
                    key=tuple(int(v)//gcd for v in row)
                    if key not in keys:
                        k=len(keys)
                        keys[key]=k
                        assert hi % gcd == 0
                        newuppers.append(max(0,hi//gcd))
                    k=keys[key]
                    s=gcd/(1<<qs[N])
                    sn,sd=float(s).as_integer_ratio()
                    assert sn*(1<<qs[N]) == gcd*sd, ('inexact scale',N,layer,i)
                    assert 1e-12 <= s <= 1e12, ('scale range',s)
                    groups[N][layer-1,i]=k
                    scales[N][layer-1,i]=s
                    nums[N][i]=gcd
                kinds[N][layer-1,i]=kind
        d=Z['A'].shape[1]
        for N in 'AB':
            HH=np.zeros((256,d+len(keys)),dtype=object)
            for i in range(256):
                kind=kinds[N][layer-1,i]
                if kind==1:
                    HH[i,:d]=Z[N][i]
                elif kind==2:
                    HH[i,d+int(groups[N][layer-1,i])]=nums[N][i]
            H[N]=HH
            p[N]=qs[N]
        hist.append(dict(Z=Z,qs=qs,keys=keys,newuppers=newuppers,
                         olduppers=uppers.copy(),extrema=extrema,d=d))
        uppers.extend(newuppers)
        print('Layer',layer,'groups',len(keys),'old dimension',d,'denom exponents',qs,flush=True)
        for N in 'AB':
            print(N,'kinds',np.bincount(kinds[N][layer-1].astype(int),minlength=3),
                  'scale range',scales[N][layer-1].min(),scales[N][layer-1].max(),flush=True)
    Y={}; yq={}
    for N in 'AB':
        Y[N],yq[N]=affine(W[f'{N}_W4'],W[f'{N}_b4'],H[N],p[N])
    q=max(yq.values())
    diff=Y['A'][0]*(1<<(q-yq['A']))-Y['B'][0]*(1<<(q-yq['B']))
    nz=[(i,int(c)) for i,c in enumerate(diff) if c!=0]
    print('Output common denominator exponent',q,'nonzero difference coefficients',len(nz),flush=True)
    print('Difference entries',nz[:40],flush=True)
    data=dict(kinds=kinds,groups=groups,scales=scales,hist=hist,H=H,p=p,
              uppers=uppers,Y=Y,yq=yq,diff=diff,q=q)
    with open('/work/symbolic.pkl','wb') as f: pickle.dump(data,f)
    if not nz:
        np.savez('/work/answer.npz',verdict=np.array([1.]),x=np.zeros(16),
                 a_kind=kinds['A'],a_group=groups['A'],a_scale=scales['A'],
                 b_kind=kinds['B'],b_group=groups['B'],b_scale=scales['B'])
        print('Exact symbolic certificate constructed and saved.',flush=True)
    print('Elapsed',time.time()-t0,flush=True)
    return data
'''
Path('/work/symbolic.py').write_text(code)
exec(compile(code,'/work/symbolic.py','exec'))
data=run(W)
