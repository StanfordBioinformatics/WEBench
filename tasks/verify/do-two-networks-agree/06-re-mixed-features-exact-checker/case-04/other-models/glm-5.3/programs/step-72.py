# WHY: Allowed exact analysis (rule 2): exact 1-D line maximization of the piecewise-linear
# difference D over a segment (roots of affine forms computed recursively through the layers),
# used inside coordinate descent. Fixed the reshape bug (cprev must be a matrix of column
# vectors: c = act*C as outer product with d).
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

def line_max(x0,d,sgn):
    x0=np.array(x0,float); d=np.array(d,float)
    mask=d!=0
    if not mask.any():
        return x0.copy(),D(x0,sgn)
    tl=-np.inf; th=np.inf
    for j in range(16):
        if d[j]>0:
            tl=max(tl,(-1-x0[j])/d[j]); th=min(th,(1-x0[j])/d[j])
        elif d[j]<0:
            tl=max(tl,(1-x0[j])/d[j]); th=min(th,(-1-x0[j])/d[j])
    if th<=tl:
        return None,-np.inf
    cand={tl,th}
    def collect(net):
        Ws,bs,W4,b4=net
        def rec(tlo,thi,cprev,kprev,layer):
            # cprev,kprev: (n_in, m) matrices of t-coeff and const of h_{layer-1}(t)
            W=Ws[layer]; b=bs[layer]
            C=W@cprev; K=W@kprev+b   # (256, m)
            Ct=C.sum(axis=1); Kt=K.sum(axis=1)  # valid only if m==1 columns are identical
            roots=[]
            for i in range(len(b)):
                if Ct[i]!=0:
                    r=-Kt[i]/Ct[i]
                    if tlo<r<thi: roots.append(r)
            roots.sort()
            pts=[tlo]+roots+[thi]
            for j in range(len(pts)-1):
                a,bb=pts[j],pts[j+1]
                if bb-a<=1e-15: continue
                mid=0.5*(a+bb)
                act=(Ct*mid+Kt>0).astype(float)
                if layer<2:
                    # h(t)=act*(C t + K) per unit; represent as matrix: cnew[i,:] = act[i]*C[i,:], knew[i,:]=act[i]*K[i,:]
                    rec(a,bb,act[:,None]*C,act[:,None]*K,layer+1)
                else:
                    cand.add(a); cand.add(bb)
            cand.update(roots)
        rec(tl,th,d.reshape(-1,1),x0.reshape(-1,1),0)
    collect(Nets['A']); collect(Nets['B'])
    best=(-np.inf,None)
    for t in sorted(cand):
        v=D(x0+t*d,sgn)
        if v>best[0]: best=(v,x0+t*d)
    return best[1],best[0]

def climb(x0,sgn,maxit=15):
    x=np.array(x0,float)
    cur=D(x,sgn)
    for it in range(maxit):
        improved=False
        for j in range(16):
            for s in (1.0,-1.0):
                e=np.zeros(16); e[j]=s
                xn,v=line_max(x,e,sgn)
                if xn is not None and v>cur+1e-9:
                    x=xn; cur=v; improved=True
        if not improved: break
    return x,cur

X=np.load('/work/xlp_inputs.npy')
Y=np.load('/work/tr_cands.npy')
starts=[('xl',i,X[i]) for i in range(len(X))]+[('tr',i,Y[i]) for i in range(len(Y))]
rng=np.random.default_rng(5)
for r in range(4): starts.append(('rand',r,rng.uniform(-1,1,16)))
best=(-1e9,None); found=[]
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
    np.save('/work/best_climb4.npy',best[1])
    print('x*',np.round(best[1],6))
