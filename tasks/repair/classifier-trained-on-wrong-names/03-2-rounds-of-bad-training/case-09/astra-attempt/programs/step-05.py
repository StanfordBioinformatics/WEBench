# WHY: Estimate a smooth drift direction by alignment between supplied weight tensors, not network behavior.
import numpy as np
D=np.load('/work/original.npz')
A=D['fc1_w']; b=D['fc1_b']
m=A.mean(1); mc=m-m.mean(); bc=b-b.mean()
coef_m=mc@A/(mc@mc)
coef_b=bc@A/(bc@mc)
K=D['conv6_w'].reshape(128,-1)
raw=np.array([D['conv6_b'],K.mean(1),np.linalg.norm(K,axis=1),D['attn_q']]).T
X=(raw-raw.mean(0))/raw.std(0)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("predictor correlation",np.corrcoef(X.T))
print("drift estimates corr",np.corrcoef(coef_m,coef_b))
for ids in [[0],[1],[0,1],[0,2],[0,1,2],[0,1,2,3]]:
    XX=np.c_[np.ones(128),X[:,ids]]
    fits=[]
    for co in [coef_m,coef_b]:
        be=np.linalg.lstsq(XX,co,rcond=None)[0]
        pred=XX@be
        fits.append(pred)
        print("indices",ids,"coefficients",be,"R2",1-np.var(co-pred)/np.var(co),
              "direction quantiles",np.quantile(pred,[0,.1,.5,.9,1]))
    print("two fitted estimates corr",np.corrcoef(*fits)[0,1])
    # Fixed construction: ridge toward a uniform direction to avoid deleting semantic weight components.
    direction=1+.5*(fits[0]-1)
    u=(A-A.mean(0))@direction/(direction@direction)
    vu=np.var(u);cv=np.mean(u*bc); vb=np.var(b)
    dr=cv**2/(vb-1/(3*128))
    print("half-strength direction: u variance, inferred drift fraction, bias slope",
          vu,dr/vu,cv/vu)
    print("projection input coefficients range",direction.min(),direction.max(),
          "row mean vs u correlation",np.corrcoef(mc,u)[0,1])
print("conv6 norm range",np.quantile(np.linalg.norm(K,axis=1),[0,.1,.5,.9,1]))
