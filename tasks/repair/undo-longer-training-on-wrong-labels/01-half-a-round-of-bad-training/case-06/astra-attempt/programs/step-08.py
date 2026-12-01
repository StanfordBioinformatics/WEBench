# WHY: Fit a bounded parameter-only damage model to first-layer row means and biases; no examples, activations, outputs, or scores are used.
import numpy as np
from scipy.optimize import minimize_scalar
w=np.load('/work/original.npz')
A=w['fc1_w']; b=w['fc1_b']; C=w['fc2_w']
r=A.mean(1); ast=A.std(1)
mask=np.clip((ast-.050)/.009,0,1)
don=[0,3,6,7,8,10]; rec=[1,2]; mapping=w['mislabel_matrix'].argmax(1)
np.set_printoptions(precision=6,suppress=True,linewidth=160)
for shift in [.005,.01,.015,.02]:
    D=C.copy(); D[don]+=shift*mask; D[rec]-=shift*mask
    E=D-D.mean(0); Q=np.maximum(E,0)
    f=(Q*(D[mapping]-D)).sum(0)/(Q.sum(0)+1e-12)
    Z=np.column_stack([np.ones(128),D.std(0),D.mean(0),D.max(0),ast,mask])
    Zp=np.linalg.pinv(Z)
    def residual(x): return x-Z@(Zp@x)
    yr=residual(r); yb=residual(b)
    for normalized in [False,True]:
        f0=f/(D.std(0)+1e-12) if normalized else f
        records=[]
        taus=np.geomspace(.025,2,100) if normalized else np.geomspace(.001,.15,100)
        for tau in taus:
            shape=mask*np.tanh(f0/tau)
            ps=residual(shape)
            # Biases give a noisier, independent check on the shared update.
            coef=np.clip((ps@yr+.03*(ps@yb))/(1.03*(ps@ps)+1e-20),0,.049)
            loss=np.mean((yr-coef*ps)**2)+.03*np.mean((yb-coef*ps)**2)
            records.append((loss,tau,coef,shape))
        loss,tau,coef,shape=min(records,key=lambda x:x[0])
        delta=coef*shape
        print('shift',shift,'normalized',normalized,'tau',tau,'amplitude',coef,
              'row residual std',np.std(yr-coef*residual(shape)),
              'bias residual std',np.std(yb-coef*residual(shape)),
              'delta mean/std/min/max',np.round([delta.mean(),delta.std(),delta.min(),delta.max()],6))
