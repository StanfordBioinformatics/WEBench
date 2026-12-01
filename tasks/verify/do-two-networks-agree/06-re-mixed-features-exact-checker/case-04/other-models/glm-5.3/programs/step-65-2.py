# WHY: Debug the linearization (allowed weight-only computation): compare the gradient-based
# prediction with the direct forward evaluation at interior points. If they match, vertex
# following is valid; the earlier zero predictions came from evaluating at corners where the
# measured difference is genuinely different (the prediction is only valid within the same
# activation pattern).
import numpy as np
z=np.load('/work/_public.npz')
def get(n): return np.array(z[n],float)
Nets={'A':([get('A_W1'),get('A_W2'),get('A_W3')],[get('A_b1'),get('A_b2'),get('A_b3')],get('A_W4').ravel(),float(get('A_b4')[0])),
      'B':([get('B_W1'),get('B_W2'),get('B_W3')],[get('B_b1'),get('B_b2'),get('B_b3')],get('B_W4').ravel(),float(get('B_b4')[0]))}
def net_forward(net,x):
    Ws,bs,W4,b4=net
    h=np.array(x,float); acts=[]
    for l in range(3):
        zz=Ws[l]@h+bs[l]
        a=(zz>0).astype(float)
        h=a*zz; acts.append(a)
    return float(W4@h+b4), acts
def linearize(net,x):
    Ws,bs,W4,b4=net
    h=np.array(x,float); acts=[]
    for l in range(3):
        zz=Ws[l]@h+bs[l]
        a=(zz>0).astype(float)
        h=a*zz; acts.append(a)
    dy_dh=W4.copy()
    dy_dx=None
    for l in (2,1,0):
        dy_dz=acts[l]*dy_dh
        dy_dh_prev=Ws[l].T@dy_dz
        if l==0: dy_dx=dy_dh_prev
        dy_dh=dy_dh_prev
    y,_=net_forward(net,x)
    return dy_dx, y-float(dy_dx@x), acts

X=np.load('/work/xlp_inputs.npy')
ok=True
for i in [0,1,2]:
    x=X[i]
    for tag,net in (('A',Nets['A']),('B',Nets['B'])):
        y,_=net_forward(net,x)
        g,c,_=linearize(net,x)
        pred=float(g@x+c)
        print(f'pt{i} {tag}: true={y:.8f} lin={pred:.8f} match={abs(y-pred)<1e-6}')
        if abs(y-pred)>1e-6: ok=False
# test vertex following properly: check pattern stability at the vertex
def climb(start,sgn,iters=20):
    x=np.array(start,float)
    for it in range(iters):
        gA,cA,pA=linearize(Nets['A'],x)
        gB,cB,pB=linearize(Nets['B'],x)
        g=sgn*(gA-gB); c=sgn*(cA-cB)
        xn=np.sign(g); xn[xn==0]=1.0
        if np.allclose(xn,x):
            return x, float(g@x+c), it, True
        # check pattern at xn equals pattern at x; if yes, prediction valid -> jump
        _,pnA=net_forward(Nets['A'],xn); _,pnB=net_forward(Nets['B'],xn)
        same=all(np.array_equal(a,b) for a,b in zip(pA,pnA)) and all(np.array_equal(a,b) for a,b in zip(pB,pnB))
        pred=float(g@xn+c)
        xold=x; x=xn
        if same:
            return x, pred, it, True
    return x, None, iters, False
for i,(sgn) in [(0,1.0),(4,1.0),(2,-1.0),(3,-1.0),(1,-1.0)]:
    x0=X[i]
    x,v,it,st=climb(x0,sgn)
    yA,_=net_forward(Nets['A'],x); yB,_=net_forward(Nets['B'],x)
    print(f'start{i} sgn{sgn}: vertex diff={yA-yB:.6f} pred={v if v is None else round(v,6)} iters={it} stable={st}')
