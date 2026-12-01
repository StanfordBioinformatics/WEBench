# WHY: Derive centering constraints from unchanged conv4 and compare weight-only downstream path masks.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/weights.npz')
def spatial_sum(w):
    kh,kw=w.shape[2:]
    vh=1-np.abs(np.arange(kh)-(kh-1)/2)/8
    vw=1-np.abs(np.arange(kw)-(kw-1)/2)/8
    return np.einsum('oihw,h,w->oi',w,vh,vw)
S4small=spatial_sum(z['conv4_w'])
S4=np.zeros((96,96))
for g in range(4):
    S4[g*24:(g+1)*24,g*24:(g+1)*24]=S4small[g*24:(g+1)*24]
b4=z['conv4_b']; S5=spatial_sum(z['conv5_w']); b5=z['conv5_b']
print("Conv4 scalar beta,m:",np.linalg.lstsq(np.c_[np.ones(96),-S4.sum(1)],b4,rcond=None)[0])
ms=[]
for lam in [.1,1,10]:
    X=np.c_[-np.ones(96),S4]
    reg=np.sqrt(lam)*np.c_[np.zeros(96),np.eye(96)]
    v=lsq_linear(np.r_[X,reg],np.r_[-b4,np.sqrt(lam)*.7*np.ones(96)],
        bounds=(np.r_[-.5,np.zeros(96)],np.r_[.5,np.full(96,2)])).x
    m=v[1:];ms.append(m)
    r=b4+S4@m-v[0]
    print("conv4 lambda",lam,"beta",v[0],"m quantiles",np.quantile(m,[0,.1,.5,.9,1]),"resid_sd",r.std())
m3=ms[1]
F=z['fc1_w']; C=z['fc2_w']-z['fc2_w'].mean(0)
B=spatial_sum(z['conv6_w'])
Ds={}
for style in ['linear','headpos','twopos','headsoft','twosoft']:
    CC=C if style=='linear' else C*(np.where(C>0,1,.0 if 'pos' in style else .25))
    E=CC@F
    if style.startswith('two'):
        E=E*np.where(E>0,1,.0 if 'pos' in style else .25)
    D=E@B
    # Remove class-common directions introduced by path masks.
    D-=D.mean(0)
    Ds[style]=D/np.linalg.norm(D,axis=1,keepdims=True)
np.savez('/work/paths2.npz', **Ds, m3=m3, S4=S4, S5=S5)
for delta in [0,.1,.2,.3]:
    r=b5+S5@(m3+delta)
    r-=r.mean()
    print("conv4-anchored centering, addition",delta,"resid sd",round(r.std(),3))
    for style,D in Ds.items():
        print(style,np.round(D@r,3))
# Regularized fits of conv5 centering to the conv4-derived prior.
for lam in [.1,1,3,10]:
    X=np.c_[-np.ones(128),S5]
    reg=np.sqrt(lam)*np.c_[np.zeros(96),np.eye(96)]
    v=lsq_linear(np.r_[X,reg],np.r_[-b5,np.sqrt(lam)*(m3+.1)],
        bounds=(np.r_[-1,np.zeros(96)],np.r_[.5,np.full(96,3)])).x
    r=b5+X@v
    print("Joint lambda",lam,"beta",round(v[0],3),"resid sd",round(r.std(),3))
    for style,D in Ds.items():
        print(style,np.round(D@r,3))
