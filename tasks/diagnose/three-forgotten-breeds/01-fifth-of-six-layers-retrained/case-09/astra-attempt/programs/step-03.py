# WHY: Measure normalized class-direction coupling across conv5 using several weight-only path conventions.
import numpy as np
w=np.load('/work/weights.npz')
F=w['fc2_w']; F=F-F.mean(0)
H=w['fc1_w']; V=w['conv6_w'][:,:,:,0]; U=w['conv5_w'][:,:,0,:]
def rn(x): return np.linalg.norm(x.reshape(x.shape[0],-1),axis=1)
def unit(x): return x/np.maximum(rn(x),1e-20).reshape((-1,)+(1,)*(x.ndim-1))
Uflat=U.reshape(128,-1)
metrics={}
for hname,h in [('signed',H),('pos',np.maximum(H,0))]:
 for vname,v in [('signed',V),('pos',np.maximum(V,0))]:
    c=F@h
    d=c@v.sum(2)
    dp=F@np.maximum(h,0)@np.maximum(v,0).sum(2)
    du=np.einsum('jo,oik->jik',d,U)
    key=hname[0]+vname[0]
    metrics[key+'_gain']=rn(du)/rn(d)
    metrics[key+'_DCgain']=rn(d@U.sum(2))/rn(d)
    metrics[key+'_bias']=unit(d)@w['conv5_b']
    metrics[key+'_mean']=unit(d)@U.sum((1,2))
    metrics[key+'_meanbias']=unit(d)@(w['conv5_b']+0.3*U.sum((1,2)))
# Magnitude normalization of conv5 rows removes folded BN scale.
Un=unit(Uflat).reshape(U.shape)
d=(F@H)@V.sum(2)
metrics['rownorm_gain']=rn(np.einsum('jo,oik->jik',d,Un))/rn(d)
# Spatially unresolved conv6 contraction, retaining all 7 conv6 offsets.
dsp=np.einsum('jo,oik->jik',F@H,V)
usp=np.einsum('jok,oip->jikp',dsp,U)
metrics['spatial_gain']=rn(usp)/rn(dsp)
metrics['spatial_DCgain']=rn(usp.sum((2,3)))/rn(dsp.sum(2))
for k,v in metrics.items():
    print(k, np.round(v,3), 'lowest', np.argsort(v)[:5])
print('\nNormalized gain ratio across layers')
for j in range(16):
    c=F[j]@H
    d=c@V.sum(2)
    print(j, 'fc1',np.linalg.norm(c)/np.linalg.norm(F[j]),
          'conv6',np.linalg.norm(d)/np.linalg.norm(c),
          'conv5',np.linalg.norm(np.einsum('o,oik->ik',d,U))/np.linalg.norm(d))
np.savez('/work/couplings.npz',**metrics)
