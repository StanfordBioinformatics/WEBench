# WHY: Build the certificate by exact interval bounds and proportional-row grouping, then compare the symbolic output expressions.
from pathlib import Path
p=Path('/work/derive.py')
p.write_text('''
import numpy as np, math, pickle
from fractions import Fraction as Q
from functools import reduce
from collections import Counter

def intweights(mat, wd):
    return np.rint(mat * wd).astype(np.int64).astype(object)
def denom(vals):
    return max(v.as_integer_ratio()[1] for v in vals)
def int_bounds(lo,hi):
    du = max(x.denominator for x in lo+hi)
    return du, np.array([int(x*du) for x in lo],dtype=object), np.array([int(x*du) for x in hi],dtype=object)

def build(W):
    K={N:np.zeros((3,256)) for N in "AB"}
    G={N:np.zeros((3,256)) for N in "AB"}
    S={N:np.ones((3,256)) for N in "AB"}
    # Column 0 is the constant; initialize the layer below the first hidden layer as the input variables.
    H={N:np.eye(17,dtype=np.int64)[1:].astype(object) for N in "AB"}
    hd=1
    lo=[Q(1)]+[Q(-1)]*16
    hi=[Q(1)]+[Q(1)]*16
    log={}
    for l in range(1,5):
        matrices={N:W[f'{N}_W{l}'] for N in "AB"}
        biases={N:W[f'{N}_b{l}'] for N in "AB"}
        wd = max(denom(m.ravel()) for m in list(matrices.values())+list(biases.values()))
        zd=wd*hd
        Z={}
        for N in "AB":
            Z[N]=intweights(matrices[N],wd)@H[N]
            Z[N][:,0]+=intweights(biases[N],wd)*hd
        log[l]=dict(Z=Z, zd=zd, lo=lo[:], hi=hi[:])
        if l==4:
            eq=np.array_equal(Z['A'],Z['B'])
            diff=(Z['A']-Z['B']).ravel()
            print("Output identity:",eq,"nonzero residual coefficients:",np.count_nonzero(diff))
            break
        du, li, ui = int_bounds(lo,hi)
        group_keys={}
        cvals=[]
        gupper=[]
        scales={N:[] for N in "AB"}
        for N in "AB":
            Pos=np.maximum(Z[N],0)
            Neg=np.minimum(Z[N],0)
            upper=Pos@ui+Neg@li
            lower=Pos@li+Neg@ui
            for i,row in enumerate(Z[N]):
                s=Q(1); j=l-1
                if upper[i]<=0:
                    K[N][j,i]=0
                elif lower[i]>=0:
                    K[N][j,i]=1
                else:
                    content=reduce(math.gcd,row)
                    key=tuple(row//content)
                    if key not in group_keys:
                        g=group_keys[key]=len(group_keys)
                        # Normalize the primitive row by an additional power of two so scales stay near one.
                        c=1<<(content.bit_length()-1)
                        cvals.append(c)
                        gupper.append(Q(upper[i]*c,zd*du*content))
                    g=group_keys[key]
                    s=Q(content,cvals[g])
                    assert Q(float(s))==s and 1e-12<=float(s)<=1e12
                    K[N][j,i]=2; G[N][j,i]=g; S[N][j,i]=float(s)
                scales[N].append(s)
        ng=len(group_keys)
        shared=set(G['A'][j,K['A'][j]==2])&set(G['B'][j,K['B'][j]==2])
        print("Layer",l,"kind counts A/B",*[dict(Counter(K[N][j].astype(int))) for N in "AB"],"groups / shared",ng,len(shared))
        assert ng<=512
        n=len(lo)
        hd=max(zd,max(s.denominator for ss in scales.values() for s in ss))
        for N in "AB":
            H[N]=np.zeros((256,n+ng),dtype=object)
            for i in range(256):
                if K[N][j,i]==1:
                    H[N][i,:n]=Z[N][i]*(hd//zd)
                if K[N][j,i]==2:
                    H[N][i,n+int(G[N][j,i])]=int(scales[N][i]*hd)
        lo.extend([Q(0)]*ng)
        hi.extend(gupper)
    with open('/work/algebra.pkl','wb') as f:
        pickle.dump((log,K,G,S),f)
    if eq:
        ans=dict(verdict=np.ones(1),x=np.zeros(16))
        for N in "AB":
            for suffix,v in [('kind',K),('group',G),('scale',S)]:
                ans[N.lower()+'_'+suffix]=v[N]
        np.savez('/work/answer.npz',**ans)
    return eq
''')
exec(p.read_text())
build(W)
