# WHY: Compare conv2 weight-direction gains against weight-derived channel-scale proxies, without using input examples or EXECUTE results.
import numpy as np
w=np.load('/work/weights.npz')
A=w['conv2_w'].reshape(64,-1)
m=np.load('/work/moment_diagnostics.npz')['original_mean_proxies']
print('Proxy channel means:',np.round(m.mean(0),3))
print('Correlation original mean proxy with current row norm:',np.corrcoef(m.mean(0),np.linalg.norm(A,axis=1))[0,1])
raw=np.load('/work/pathstats.npz')['signed']
guided=np.load('/work/class_weight_directions_conv2.npy').mean((2,3))
dirs={'signed':raw,'centered signed':raw-raw.mean(1,keepdims=True),
      'guided':guided,'centered guided':guided-guided.mean(0)}
saved={}
for label,D in dirs.items():
    vals=[]
    for mean in m:
        for floor in [.05,.15,.25]:
            scale=np.maximum(mean,floor)
            # Expected isotropic gain adjusted for original channel scale.
            val=np.linalg.norm(D@A,axis=1)/np.sqrt(np.sum(D*D*scale[None,:]**2,axis=1))
            val=val/np.mean(val)
            vals.append(val)
    vals=np.array(vals)
    score=vals.mean(0);saved[label]=score
    print(label, 'relative gain',np.round(score,3),'smallest',np.argsort(score)[:7])
# Spatial smoothness, channel mixing, and one-dimensional kernel mean contractions.
for mode in ['dc','spatial_residual','channel_residual','spatial_laplacian']:
    a=w['conv2_w'].copy()
    if mode=='dc': a=a.mean((2,3),keepdims=True)
    elif mode=='spatial_residual': a-=a.mean((2,3),keepdims=True)
    elif mode=='channel_residual':a-=a.mean(1,keepdims=True)
    elif mode=='spatial_laplacian':
        a=np.concatenate([np.diff(a,axis=2).reshape(64,-1),np.diff(a,axis=3).reshape(64,-1)],1)
    a=a.reshape(64,-1)
    norms=np.linalg.norm(raw@a,axis=1)/np.linalg.norm(raw,axis=1)
    print(mode,np.round(norms/norms.mean(),3),'smallest',np.argsort(norms)[:6])
np.savez('/work/gain_diagnostics.npz',**saved)
