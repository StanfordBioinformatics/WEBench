# WHY: Analyze EXECUTE pass 1, comparing the fixed construction with the source.
import numpy as np,json
p=np.load('/work/pass_1.npz')
print('Keys:',p.files)
a=p['answer__outputs']
s=p['source__outputs']
err=np.abs(a-s)
print('Maximum error:',err.max())
print('Per output:',err.max(axis=(0,1)))
print('Per sequence:',err.max(axis=(1,2)))
print('RMS:',np.sqrt(np.mean((a-s)**2)))
print('Steps exceeding 1e-4:',np.count_nonzero(np.max(err,axis=2)>1e-4))
idx=np.unravel_index(np.argmax(err),err.shape)
print('Worst index:',idx,'source:',s[idx],'GRU:',a[idx])
layout=json.load(open('/work/layout.json'))
scales=np.load('/work/canonical.npz')['scales']
hs=p['source__state']/scales
ha=p['answer__state']
for old,new in layout['automaton'].items():
    print('Discrete state',old,'error',np.max(np.abs(hs[:,:,int(old)]-ha[:,:,new])))
print('First-counter pulse mismatch:',
      np.max(np.abs(hs[:,:,45]-ha[:,:,layout['pulse']])))
print('Second-counter pulse maximum:',np.max(hs[:,:,7]))
print('First-counter pulses per sequence:',np.sum(hs[:,:,45],axis=1))
