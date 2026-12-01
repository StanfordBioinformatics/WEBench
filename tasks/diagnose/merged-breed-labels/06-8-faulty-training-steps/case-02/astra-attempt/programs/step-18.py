# WHY: Estimate output-weight offsets after accounting for nonlinear weight-only measures of prior training strength.
import numpy as np
from scipy.stats import skew
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']
m=F.mean(1); u,s,vt=np.linalg.svd(F-m[:,None],full_matrices=False)
L=(u[:,:9]*np.sqrt(np.maximum(s[:9]**2-4/3,0)))@vt[:9]
strength=np.linalg.norm(L,axis=1)
learned=V@u[:,:9]@u[:,:9].T
R=V-learned
for qlo,qhi in [(0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,1)]:
    mask=(strength>=np.quantile(strength,qlo))&(strength<=np.quantile(strength,qhi))
    print('strength quantiles',qlo,qhi,'n',mask.sum(),'residual means',R[:,mask].mean(1))
for predictors_name,extra in [
    ('none',np.empty((128,0))),
    ('strength',strength[:,None]),
    ('strength_squared',(strength**2)[:,None]),
    ('F_variance',F.var(1)[:,None]),
    ('F_variance_and_mean',np.column_stack([F.var(1),m])),
    ('strength_and_square',np.column_stack([strength,strength**2])),
    ('strength_and_Fmean',np.column_stack([strength,m]))
]:
    design=np.column_stack([np.ones(128),u[:,:9],extra])
    coeff=np.linalg.lstsq(design,V.T,rcond=None)[0]
    err=V.T-design@coeff
    se=np.sqrt(np.linalg.inv(design.T@design)[0,0]*np.sum(err**2,axis=0)/(128-design.shape[1]))
    print(predictors_name,'intercepts',coeff[0],'se',se)
for term in ['square','abs','positive_square']:
    offsets=[]; ses=[]
    for j in range(12):
        t=learned[j]
        nonlinear=t*t if term=='square' else np.abs(t) if term=='abs' else np.maximum(t,0)**2
        design=np.column_stack([np.ones(128),u[:,:9],nonlinear])
        coef=np.linalg.lstsq(design,V[j],rcond=None)[0]
        err=V[j]-design@coef
        offsets.append(coef[0])
        ses.append(np.sqrt(np.linalg.inv(design.T@design)[0,0]*np.sum(err**2)/(128-design.shape[1])))
    print('nonlinear',term,'offsets',offsets,'se',ses)
