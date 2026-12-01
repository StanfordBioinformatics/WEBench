# WHY: Increase the safety margin well above 1: continue the exact coordinate-descent climb
# (line_max via exact breakpoint enumeration) from the current witness, with more iterations
# and both signs, then verify exactly in rational arithmetic.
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
def D(x,sgn=1.0): return sgn*(net_out(Nets['A'],x)-net_out(Nets['B'],x))
def line_max(x0,d,sgn):
    x0=np.array(x0,float); d=np.array(d,float)
    mask=d!=0
    if not mask.any(): return x0.copy(),D(x0,sgn)
    tl=-np.inf; th=np.inf
    for j in range(16):
        if d[j]>0: tl=max(tl,(-1-x0[j])/d[j]); th=min(th,(1-x0[j])/d[j])
        elif d[j]<0: tl=max(tl,(1-x0[j])/d[j]); th=min(th,(-1-x0[j])/d[j])
    if th<=tl: return None,-np.inf
    cand={tl,th}
    def collect(net):
        Ws,bs,W4,b4=net
        def rec(tlo,thi,cprev,kprev,layer):
            W=Ws[layer]; b=bs[layer]
            C=W@cprev; K=W@kprev+b
            Ct=C.sum(axis=1); Kt=K.sum(axis=1)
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
                if layer<2: rec(a,bb,act[:,None]*C,act[:,None]*K,layer+1)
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
def climb(x0,sgn,maxit=25):
    x=np.array(x0,float); cur=D(x,sgn)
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
x=np.load('/work/found_witness.npy')
for sgn in (-1.0,1.0):
    x,v=climb(x,sgn,30)
    print('sgn',sgn,'value',v)
    if v>1.0:
        np.save('/work/found_witness2.npy',x)
        print('improved witness',np.round(x,6))
        break
else:
    np.save('/work/found_witness2.npy',x)
    print('no improvement; keep original witness margin 1.0051')
