# WHY: Allowed exact analysis (rule 2): the region-LP hill-climb reached |D| = 0.84 but gets
# stuck when the LP optimum crosses a pattern boundary. Improve it: when the LP optimum's true
# value does not improve, do a backtracking line search along the segment from the current x to
# the LP optimum, jumping to the first breakpoint where the pattern changes (computed exactly
# by bisection on the exact forward function), then re-linearize. This makes the climb able to
# cross region boundaries.
import numpy as np
from scipy.optimize import linprog
z=np.load('/work/_public.npz')
def get(n): return np.array(z,n if False else n)
def get(name): return np.array(z[name],float)
Nets={'A':([get('A_W1'),get('A_W2'),get('A_W3')],[get('A_b1'),get('A_b2'),get('A_b3')],get('A_W4').ravel(),float(get('A_b4')[0])),
      'B':([get('B_W1'),get('B_W2'),get('B_W3')],[get('B_b1'),get('B_b2'),get('B_b3')],get('B_W4').ravel(),float(get('B_b4')[0]))}

def net_out(net,x):
    Ws,bs,W4,b4=net
    h=np.array(x,float)
    for l in range(3):
        h=np.maximum(Ws[l]@h+bs[l],0)
    return float(W4@h+b4)

def patterns(net,x):
    Ws,bs,W4,b4=net
    h=np.array(x,float); acts=[]
    for l in range(3):
        zz=Ws[l]@h+bs[l]
        a=(zz>0).astype(float)
        h=a*zz; acts.append(a)
    return acts

def linearize(net,x):
    Ws,bs,W4,b4=net
    h=np.array(x,float); acts=[]
    for l in range(3):
        zz=Ws[l]@h+bs[l]
        a=(zz>0).astype(float)
        h=a*zz; acts.append(a)
    dy_dh=W4.copy(); dy_dx=None
    for l in (2,1,0):
        dy_dz=acts[l]*dy_dh
        dy_dh=Ws[l].T@dy_dz
        if l==0: dy_dx=dy_dh
    y=net_out(net,x)
    return dy_dx, y-float(dy_dx@x), acts

def region_rows(net,acts):
    Ws,bs,W4,b4=net
    rows=[]; rhs=[]
    C=Ws[0].copy(); k=bs[0].copy()
    for i in range(256):
        if acts[0][i]==1: rows.append(-C[i]); rhs.append(-k[i])
        else: rows.append(C[i]); rhs.append(-k[i])
    T=C*acts[0][:,None]; tk=k*acts[0]
    for l in (1,2):
        C2=Ws[l]@T; k2=Ws[l]@tk+bs[l]
        for i in range(256):
            if acts[l][i]==1: rows.append(-C2[i]); rhs.append(-k2[i])
            else: rows.append(C2[i]); rhs.append(-k2[i])
        T=C2*acts[l][:,None]; tk=k2*acts[l]
    return np.array(rows), np.array(rhs)

def D(x,sgn):
    return sgn*(net_out(Nets['A'],x)-net_out(Nets['B'],x))

def climb(x0,sgn,maxit=60):
    x=np.array(x0,float)
    cur=D(x,sgn)
    for it in range(maxit):
        gA,cA,pA=linearize(Nets['A'],x)
        gB,cB,pB=linearize(Nets['B'],x)
        g=gA-gB; c=cA-cB
        rA,bA=region_rows(Nets['A'],pA); rB,bB=region_rows(Nets['B'],pB)
        A=np.vstack([rA,rB]); b=np.concatenate([bA,bB])
        res=linprog(-sgn*g, A_ub=A, b_ub=b, bounds=[(-1,1)]*16, method='highs')
        if res.status!=0: break
        xs=res.x
        if D(xs,sgn)>cur+1e-9:
            x=xs; cur=D(xs,sgn); continue
        # backtracking: find farthest t in [0,1] where pattern (both nets) stays same
        pa=patterns(Nets['A'],x); pb=patterns(Nets['B'],x)
        lo=0.0; hi=1.0
        def same(t):
            xx=x+t*(xs-x)
            return all(np.array_equal(u,v) for u,v in zip(pa,patterns(Nets['A'],xx))) and \
                   all(np.array_equal(u,v) for u,v in zip(pb,patterns(Nets['B'],xx)))
        if not same(1e-9): break
        for _ in range(30):
            mid=(lo+hi)/2
            if same(mid): lo=mid
            else: hi=mid
        t=lo
        if t<1e-6: break
        x=x+t*(xs-x)
        newv=D(x,sgn)
        if newv>cur+1e-9:
            cur=newv
        else:
            # move slightly past the boundary
            x=x+1e-4*(xs-x)/max(np.linalg.norm(xs-x),1e-12)
            cur=D(x,sgn)
    return x,cur

starts=[]
for f in ('xlp_inputs.npy','tr_cands.npy','milp_inputs.npy'):
    try:
        X=np.load('/work/'+f)
        for i in range(len(X)): starts.append((f,i,X[i].copy()))
    except Exception: pass
rng=np.random.default_rng(11)
for r in range(8): starts.append(('rand',r,rng.uniform(-1,1,16)))
best=(-1e9,None)
found=[]
for f,i,s in starts:
    for sgn in (1.0,-1.0):
        x,v=climb(s,sgn)
        if v>best[0]: best=(v,x,f+str(i),sgn)
        if v>1.0:
            found.append((v,x,f,i,sgn)); print('FOUND >1:',f,i,sgn,round(v,4))
print('best',best[0],best[2],best[3])
if found:
    found.sort(key=lambda t:-t[0])
    np.save('/work/found_witness.npy',found[0][1])
    print('witness',np.round(found[0][1],6))
else:
    np.save('/work/best_climb2.npy',best[1])
    print('x*',np.round(best[1],6))
