# WHY: Examine initialization-like residual distributions in fc1 and estimate row translations from weights alone.
import numpy as np
from scipy.stats import kurtosis
from scipy.special import ndtr
from scipy.optimize import minimize_scalar, least_squares
D=np.load("/work/weights.npz"); A=D["fc1_w"]; B=D["fc2_w"]
m=A.mean(1); Ac=A-m[:,None]
U,s,V=np.linalg.svd(Ac,full_matrices=False)
cs=np.zeros((2,12)); cs[0,2]=3; cs[0,[3,8,10]]=-1
cs[1,4]=3; cs[1,[0,1,7]]=-1
ds=cs@B
rn=np.linalg.norm(Ac,axis=1); bn=np.linalg.norm(B-B.mean(0),axis=0)
X=np.column_stack([np.ones(128),(rn-.72)/.05,(bn-.25)/.05,ds.T])
outs={}
for k in [0,4,6,8,10,12]:
    R=A-(U[:,:k]*s[:k])@V[:k]
    Rc=R-R.mean(1,keepdims=True)
    var=np.mean(Rc**2); kur=kurtosis(Rc.ravel())
    a=max(0.,-kur*var*var*7.5)**.25
    sig=np.sqrt(max(var-a*a/3,1e-6))
    print("rank",k,"resid std",np.sqrt(var),"kurtosis",kur,"uniform halfwidth",a,"gaussian sd",sig)
    # A uniform-plus-Gaussian weight-density model, not a network output model.
    shifts=[]
    for row in R:
        def loss(t):
            p=ndtr((row-t+a)/sig)-ndtr((row-t-a)/sig)
            return -np.log(np.maximum(p,1e-200)).sum()
        opt=minimize_scalar(loss,bounds=(row.mean()-.03,row.mean()+.03),method="bounded",
                            options={"xatol":1e-10})
        shifts.append(opt.x)
    shifts=np.array(shifts)
    p=np.linalg.lstsq(X,shifts,rcond=None)[0]
    res=shifts-X@p
    print("offset minus rowmean std",np.std(shifts-m),"regression coeff",np.round(p,6),
          "regression residual sd",np.std(res))
    print("offset corr with rowmean",np.corrcoef(shifts,m)[0,1])
    outs["k"+str(k)]=shifts
np.savez("/work/location_estimates.npz",**outs)
