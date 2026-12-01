# WHY: Compare weight-derived common-update directions, accounting for coordinate scaling and outliers.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']; b=z['fc2_b']
bad=np.array([0,1,2,4,5,6,8,10,11]); good=np.array([3,7,9])
m=A.mean(1); bm=B[bad].mean(0); gm=B[good].mean(0); d=gm-bm
cs=np.sqrt(np.mean((B-B.mean(0))**2,axis=0))
vectors={'d':d,'goodmean':gm,'goodmean_centered':gm-gm.mean(),
         'd_rms':d/np.sqrt(np.mean(B**2,axis=0)),
         'd_std':d/(cs+.025),
         'd_clip_0.1':np.clip(d,-.1,.1),
         'd_tanh':np.tanh(d/.1),
         'good_tanh':np.tanh(gm/.07),
         'goodbad_t':d/np.sqrt(B[good].var(0)+B[bad].var(0)+.005)}
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,t in vectors.items():
    x=np.c_[np.ones(128),t]
    coef=np.linalg.lstsq(x,m,rcond=None)[0]
    res=m-x@coef
    print(name,'corr',np.corrcoef(t,m)[0,1], 'coef',coef,
          'residual rms',np.sqrt(np.mean(res**2)), 'a corr',np.corrcoef(t,a)[0,1])
print('correlations excluding high-mean and extreme negative-output units')
mask=(m<.03)&(bm>-.2)
for name,t in vectors.items():
    print(name,np.corrcoef(t[mask],m[mask])[0,1])
print('mean and std of m in neuron subsets')
for name,mask in [('high_m',m>.03),('low_m',m<-.02),('high_std',A.std(1)>.075),('low_std',A.std(1)<.06),
                  ('targets_agree',B[good].std(0)<.02),('targets_differ',B[good].std(0)>.08)]:
    print(name,int(mask.sum()),np.mean(m[mask]),np.std(m[mask]),np.mean(a[mask]),np.mean(d[mask]))
print('fc1 full-matrix energy explained by these directions')
for name,t in vectors.items():
    t=t/np.linalg.norm(t)
    print(name, 'frac',np.linalg.norm(t@A)**2/np.linalg.norm(A)**2,
          'input_direction_constant_alignment',np.sum(t@A)/(np.sqrt(128)*np.linalg.norm(t@A)))
