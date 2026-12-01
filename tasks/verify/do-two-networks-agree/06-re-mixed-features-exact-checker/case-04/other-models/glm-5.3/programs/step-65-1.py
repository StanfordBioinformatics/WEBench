# WHY: Allowed exact analysis (rule 2), debug: the vertex-following climb collapsed to a corner
# and the predicted difference became 0, meaning the linearization or the "pred" bookkeeping is
# wrong (or the gradient is tiny at corners). Verify the linearization against EXECUTE-measured
# differences: compute y_A, y_B forward in exact weight arithmetic (weights only, allowed),
# and compare with the linear model's prediction at the sampled points. Also print gradient norms.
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
    # backward
    # dh3/dz3 = a3 ; dy/dz3 = W4*a3
    g=W4*acts[2]            # dy/dz3 (256,)
    g=Ws[2].T@((acts[2]*0+1)*g*0 + (Ws[2].T@ (acts[2]*g))*0 + Ws[2].T@(acts[2]*g))
    # oops: dy/dh2 = W3^T (a3 * (dy/dz3)) -- but dy/dz3 already has a3
    g=Ws[2].T@(acts[2]*(W4*acts[2]))   # wrong: double-count a3
    # correct: h3 = a3*z3, dy/dh3 = W4. dh3/dz3 = a3. dy/dz3 = W4*a3. dy/dh2 = W3^T (dy/dz3)
    g=Ws[2].T@(W4*acts[2])
    g=Ws[1].T@(acts[2]*0 + g)  # dy/dh1
    # careful chain: dy/dz2 = dy/dh3 * a2? No:
    # h2 = a2*z2 ; dh2/dz2 = a2 ; dy/dz2 = dy/dh2 * a2
    g=Ws[1].T@(acts[2]*0)
    # restart cleanly
    dy_dh3=W4.copy()                     # (256,)
    dy_dz3=acts[2]*dy_dh3                # h3 = a3 * z3
    dy_dh2=Ws[2].T@dy_dz3
    dy_dz2=acts[1]*dy_dh2
    dy_dh1=Ws[1].T@dy_dz2
    dy_dz1=acts[0]*dy_dh1
    dy_dx=Ws[0].T@dy_dz1
    y,_=net_forward(net,x)
    return dy_dx, y-float(dy_dx@x), acts

X=np.load('/work/xlp_inputs.npy')
for i in range(4):
    x=X[i]
    yA,_=net_forward(Nets['A'],x); yB,_=net_forward(Nets['B'],x)
    gA,cA,_=linearize(Nets['A'],x); gB,cB,_=linearize(Nets['B'],x)
    print('pt',i,'true yA',round(yA,6),'yB',round(yB,6),'diff',round(yA-yB,6))
    print('   linear A at x:',round(float(gA@x+cA),6),'linear B:',round(float(gB@x+cB),6))
    print('   |gA|',np.linalg.norm(gA),'|gB|',np.linalg.norm(gB),'|gA-gB|',np.linalg.norm(gA-gB))
