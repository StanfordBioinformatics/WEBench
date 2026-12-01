# WHY: Allowed exact analysis (rule 2): exact 1-D maximization of the piecewise-linear
# difference D along a line. On a segment, all pre-activations are affine given the patterns of
# the layers below, so the breakpoints are exactly the roots of the affine forms; recursion over
# the three layers gives subintervals on which D is linear, so the max over the segment is
# attained at a subinterval endpoint and computed exactly (weights only). Coordinate descent
# plus region-LP directions with this exact line search should push |D| above 1.
import numpy as np
z=np.load('/work/_public.npz')
def get(n): return np.array(z[n],float)
Nets={'A':([get('A_W1'),get('A_W2'),get('A_W3')],[get('A_b1'),get('A_b2'),get('A_b3')],get('A_W4').ravel(),float(get('A_b4')[0])),
      'B':([get('B_W1'),get('B_W2'),get('B_W3')],[get('B_b1'),get('B_b2'),get('B_b3')],get('B_W4').ravel(),float(get('B_b4')[0]))}

def net_out(net,x):
    Ws,bs,W4,b4=net
    h=np.array(x,float)
    for l in range(3):
        h=np.maximum(Ws[l]@h+bs[l],0)
    return float(W4@h+b4)

def D(x,sgn=1.0):
    return sgn*(net_out(Nets['A'],x)-net_out(Nets['B'],x))

def line_max(x0,d,sgn,t0=0.0,t1=None,maxnodes=200000):
    # x(t)=x0+t d clipped to box: find t-range within box
    x0=np.array(x0,float); d=np.array(d,float)
    lo=np.where(d>0,(-1-x0)/np.where(d!=0,d,1),np.where(d<0,(1-x0)/np.where(d!=0,d,1),-np.inf))
    hi=np.where(d>0,(1-x0)/np.where(d!=0,d,1),np.where(d<0,(-1-x0)/np.where(d!=0,d,1),np.inf))
    mask=d!=0
    tl=max(t0,np.max(lo[mask]) if mask.any() else t0)
    th=min(t1 if t1 is not None else np.inf,np.min(hi[mask]) if mask.any() else np.inf)
    if th<tl: return None,-np.inf
    cands=[tl,th]
    nodes=0
    def recurse(net,tlo,thi,c1,k1,layer):
        # c1,k1: affine coefficients of h_{layer-1}(t) (array of vectors) ; returns roots of layer z
        nonlocal nodes
        W=net[0][layer]; b=net[1][layer]
        C=W@c1; K=W@k+b
        roots=[]
        for i in range(len(b)):
            if C[i]!=0:
                r=-K[i]/C[i]
                if tlo<r<thi: roots.append(r)
        roots.sort()
        pts=[tlo]+roots+[thi]
        out=[]
        for j in range(len(pts)-1):
            a,bb=pts[j],pts[j+1]
            if bb-a<=0: continue
            act=(C*0.5*(a+bb)+K>0).astype(float)
            h_c=c1*act[None,:] if layer>0 else c1*act[None,:]
            # h = act * z ; z = C t + K -> h coefficients: act*C (per unit) times c1? careful:
            # h_layer(t) = act * (C t + K): coefficient vector per unit: act*C (t-coeff), act*K (const)
            hc=(act*C)[:,None]*c1 if False else None
            # we need h as vector-valued affine: h(t) = act*(C t + K). For next layer we need
            # c (matrix t-coeffs) and k (const). Represent directly:
            yield (a,bb,act,C,K)
    # Instead of generators, do explicit recursion collecting candidate t values.
    def collect(net):
        Ws,bs,W4,b4=net
        cand=set([tl,th])
        def rec(tlo,thi,cprev,kprev,layer):
            W=Ws[layer]; b=bs[layer]
            C=W@cprev; K=W@kprev+b
            roots=[]
            for i in range(len(b)):
                if C[i]!=0:
                    r=-K[i]/C[i]
                    if tlo<r<thi: roots.append(r)
            roots.sort()
            pts=[tlo]+roots+[thi]
            for j in range(len(pts)-1):
                a,bb=pts[j],pts[j+1]
                if bb-a<=1e-15: continue
                mid=0.5*(a+bb)
                act=(C*mid+K>0).astype(float)
                if layer<2:
                    cnew=(act*C)[:,None]*0+0 # h(t)=act*(C t+K): as vector affine: coef_t = act*C, const = act*K
                    # for next layer we need h as affine vector: c = act*C (shape n), k = act*K
                    rec(a,bb,(act*C).reshape(-1,1)*np.ones((1,1))*0+ (act*C)[:,None]*np.ones((1,cprev.shape[1])) if False else (act*C)[:,None]*np.ones((1,cprev.shape[1])),
                        (act*K)[:,None]*np.ones((1,cprev.shape[1])))
                else:
                    cand.add(a); cand.add(bb)
                    cand.update(roots)
        # layer1: cprev = d (16,), kprev = x0
        rec(tl,th,d.reshape(-1,1),x0.reshape(-1,1),0)
        return cand
    cA=collect(Nets['A']); cB=collect(Nets['B'])
    allc=sorted(cA|cB)
    best=(-np.inf,None)
    for t in allc:
        v=D(x0+t*d,sgn)
        if v>best[0]: best=(v,x0+t*d,t)
    return best[1],best[0]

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

from scipy.optimize import linprog
def climb(x0,sgn,maxit=40):
    x=np.array(x0,float)
    cur=D(x,sgn)
    for it in range(maxit):
        improved=False
        # region-LP direction with exact line search
        gA,cA,pA=linearize(Nets['A'],x)
        gB,cB,pB=linearize(Nets['B'],x)
        g=gA-gB
        rA,bA=region_rows(Nets['A'],pA); rB,bB=region_rows(Nets['B'],pB)
        A=np.vstack([rA,rB]); b=np.concatenate([bA,bB])
        res=linprog(-sgn*g,A_ub=A,b_ub=b,bounds=[(-1,1)]*16,method='highs')
        if res.status==0:
            xs=res.x
            xn,v=line_max(x,xs-x,sgn)
            if v>cur+1e-9:
                x=xn; cur=v; improved=True
        # coordinate exact line searches
        for j in range(16):
            e=np.zeros(16); e[j]=1.0
            xn,v=line_max(x,e,sgn)
            if v>cur+1e-9:
                x=xn; cur=v; improved=True
            xn,v=line_max(x,-e,sgn)
            if v>cur+1e-9:
                x=xn; cur=v; improved=True
        if not improved: break
    return x,cur

X=np.load('/work/xlp_inputs.npy')
best=(-1e9,None)
found=[]
starts=[(f,i,X[i].copy()) for f in ('xlp_inputs.npy','tr_cands.npy') for i in range(np.load('/work/'+f).shape[0])]
rng=np.random.default_rng(5)
for r in range(4): starts.append(('rand',r,rng.uniform(-1,1,16)))
for f,i,s in starts:
    for sgn in (1.0,-1.0):
        x,v=climb(s,sgn)
        if v>best[0]: best=(v,x,f,i,sgn)
        if v>1.0:
            found.append((v,x)); print('FOUND >1:',f,i,sgn,round(v,4))
print('best',best[0],best[2],best[3],best[4])
if found:
    found.sort(key=lambda t:-t[0])
    np.save('/work/found_witness.npy',found[0][1])
    print('witness x',np.round(found[0][1],6))
else:
    np.save('/work/best_climb3.npy',best[1])
    print('x*',np.round(best[1],6))
