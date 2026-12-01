# WHY: Allowed exact analysis (rule 2): use the TRUE piecewise-linear structure. Fix an
# activation pattern (from interval bounds around a current point), which makes the network
# difference an exact linear function of x; maximize it by LP; the optimum lies at a vertex of
# the box with the SAME pattern if the pattern is stable. Iterate this exact vertex-following
# hill-climb from several starts. This uses weights only.
import numpy as np
z=np.load('/work/_public.npz')
def get(n): return np.array(z[n],float)
Nets={'A':([get('A_W1'),get('A_W2'),get('A_W3')],[get('A_b1'),get('A_b2'),get('A_b3')],get('A_W4').ravel(),float(get('A_b4')[0])),
      'B':([get('B_W1'),get('B_W2'),get('B_W3')],[get('B_b1'),get('B_b2'),get('B_b3')],get('B_W4').ravel(),float(get('B_b4')[0]))}

def net_forward(net,x,pat=None):
    Ws,bs,W4,b4=net
    h=x; acts=[]
    for l in range(3):
        z=Ws[l]@h+bs[l]
        if pat is None: a=(z>0).astype(float)
        else: a=pat[l]
        h=a*z
        acts.append(a)
    return W4@h+b4, acts

def linearize(net,x):
    # returns linear coefficients c (16,) and const, plus activation pattern
    Ws,bs,W4,b4=net
    h=x; acts=[]
    # forward to get pattern
    for l in range(3):
        z=Ws[l]@h+bs[l]
        a=(z>0).astype(float)
        h=a*z; acts.append(a)
    # backward: d y / d x
    # y = W4 h3 + b4, h3 = a3 * (W3 h2 + b3), etc.
    # gradient wrt h_{l-1}
    # v = d y / d h_l
    # start: dy/dh3 = W4 * a3
    v=acts[2]*W4  # (256,)
    # dh3/dh2 = a3 * W3 (diag(a3) W3)
    # dh2/dh1 = a2 * W2
    # dh1/dx = a1 * W1
    v=v*acts[2] if False else v
    # careful: dy/dh2 = W3^T (a3 * v) ... standard backprop
    g=v  # dy/dh3 already includes a3 (since h3 = a3*z3, d h3/d z3 = a3)
    # dy/dh2 = W3^T (a3 * g) where g=dy/dh3 = a3*W4
    g2=W3t(Ws[2],acts[2],g)
    g1=W3t(Ws[1],acts[1],g2)
    gx=W3t(Ws[0],acts[0],g1)
    # const: y - gx·x
    y,_=net_forward(net,x)
    return gx, y-float(gx@x), acts

def W3t(W,a,g):
    # dy/dh_prev = W^T (a*g)
    return W.T@(a*g)

def climb(start, sgn=1.0, iters=30):
    x=np.array(start,float)
    seen=[]
    for it in range(iters):
        gA,cA,pA=linearize(Nets['A'],x)
        gB,cB,pB=linearize(Nets['B'],x)
        g=sgn*(gA-gB); c=sgn*(cA-cB)
        # maximize g·x over [-1,1]^16 -> x* = sign(g)
        xn=np.sign(g)
        xn[xn==0]=1.0
        seen.append((x.copy(),float(g@x+c)))
        if np.allclose(xn,x): 
            x=xn; break
        x=xn
    return x,seen

X=np.load('/work/tr_cands.npy')
starts=[('c0',X[0],1.0),('c1',X[1],-1.0),('c2',X[2],1.0),('c3',X[3],-1.0),
        ('c4',X[4],1.0),('c5',X[5],-1.0),('c6',X[6],1.0),('c7',X[7],-1.0)]
out=[]
for name,s,sgn in starts:
    x,hist=climb(s,sgn)
    print(name,'sgn',sgn,'iters',len(hist),'last pred',round(hist[-1][1],3))
    out.append(x)
out=np.array(out)
np.save('/work/vf_cands.npy',out)
print(np.round(out,3))
