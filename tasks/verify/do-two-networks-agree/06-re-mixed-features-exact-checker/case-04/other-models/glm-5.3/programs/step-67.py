# WHY: Allowed exact analysis (rule 2). D(x) = y_A - y_B is piecewise linear. Given a full
# activation pattern (both nets), all pre-activations are affine in x, so the region is a
# polytope {x in box: sign constraints}, D is linear there, and its max over the region is a
# tiny LP (16 variables). Iterating this region-LP hill-climb from many starts optimizes the
# exact D using weights only, no network sampling.
import numpy as np
from scipy.optimize import linprog
z=np.load('/work/_public.npz')
def get(n): return np.array(z[n],float)
Nets={'A':([get('A_W1'),get('A_W2'),get('A_W3')],[get('A_b1'),get('A_b2'),get('A_b3')],get('A_W4').ravel(),float(get('A_b4')[0])),
      'B':([get('B_W1'),get('B_W2'),get('B_W3')],[get('B_b1'),get('B_b2'),get('B_b3')],get('B_W4').ravel(),float(get('B_b4')[0]))}

def forward_pattern(net,x):
    Ws,bs,W4,b4=net
    h=np.array(x,float); acts=[]; 
    for l in range(3):
        zz=Ws[l]@h+bs[l]
        a=(zz>0).astype(float)
        h=a*zz; acts.append(a)
    return acts

def net_out(net,x):
    Ws,bs,W4,b4=net
    h=np.array(x,float)
    for l in range(3):
        zz=Ws[l]@h+bs[l]
        h=np.maximum(zz,0)
    return float(W4@h+b4)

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
    y,_=net_out(net,x)
    return dy_dx, y-float(dy_dx@x), acts

def region_lp(net, acts, g, c, sgn):
    # build sign constraints: rows A x <= b
    Ws,bs,W4,b4=net
    # affine forms of z per layer given pattern
    rows=[]; rhs=[]
    # layer 1
    C=np.zeros((256,16)); k=bs[0].copy()  # z1 = C x + k
    C=Ws[0].copy(); k=bs[0].copy()
    for i in range(256):
        if acts[0][i]==1: rows.append(-C[i]); rhs.append(-k[i])
        else: rows.append(C[i]); rhs.append(-k[i])
    # t1 = a1 * z1
    T=C*acts[0][:,None]; tk=k*acts[0]
    for l in (1,2):
        C2=Ws[l]@T; k2=Ws[l]@tk+bs[l]
        for i in range(256):
            if acts[l][i]==1: rows.append(-C2[i]); rhs.append(-k2[i])
            else: rows.append(C2[i]); rhs.append(-k2[i])
        T=C2*acts[l][:,None]; tk=k2*acts[l]
    A=np.array(rows); b=np.array(rhs)
    # maximize sgn*(g·x+c) -> minimize -sgn*g·x
    res=linprog(-sgn*g, A_ub=A, b_ub=b, bounds=[(-1,1)]*16, method='highs')
    if res.status!=0: return None,None
    return res.x, float(sgn*(g@res.x+c))

def climb(x0, sgn, maxit=40):
    x=np.array(x0,float)
    cur=sgn*(net_out(Nets['A'],x)-net_out(Nets['B'],x))
    for it in range(maxit):
        gA,cA,pA=linearize(Nets['A'],x)
        gB,cB,pB=linearize(Nets['B'],x)
        g=gA-gB; c=cA-cB
        xs,vA=region_lp(Nets['A'],pA,g,c,sgn)
        if xs is None: break
        xs2,vB=region_lp(Nets['B'],pB,g,c,sgn)
        # combine: use both nets' constraints
        # redo with combined rows
        rows=[]; rhs=[]
        for net,acts in ((Nets['A'],pA),(Nets['B'],pB)):
            Ws,bs,W4,b4=net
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
        A=np.array(rows); b=np.array(rhs)
        res=linprog(-sgn*g, A_ub=A, b_ub=b, bounds=[(-1,1)]*16, method='highs')
        if res.status!=0: break
        xs=res.x
        v=float(sgn*(g@xs+c))
        truev=sgn*(net_out(Nets['A'],xs)-net_out(Nets['B'],xs))
        if truev>cur+1e-9:
            x=xs; cur=truev
        else:
            break
    return x, cur

# starts
starts=[]
for f in ('xlp_inputs.npy','tr_cands.npy','milp_inputs.npy'):
    try:
        X=np.load('/work/'+f)
        for i in range(len(X)): starts.append((f,i,X[i].copy()))
    except Exception as e: print('skip',f,e)
rng=np.random.default_rng(3)
for r in range(10): starts.append(('rand',r,rng.uniform(-1,1,16)))
best=None
for f,i,s in starts:
    for sgn in (1.0,-1.0):
        x,v=climb(s,sgn)
        if best is None or v>best[0]:
            best=(v,x,f,i,sgn)
        if v>1.0:
            print('FOUND >1:',f,i,sgn,v)
print('best so far:',best[0],'from',best[2],best[3],best[4])
np.save('/work/best_climb.npy',best[1])
print('x*',np.round(best[1],6))
print('yA',net_out(Nets['A'],best[1]),'yB',net_out(Nets['B'],best[1]))
