# WHY: Analyze saved EXECUTE outputs and states; no network is run and no weights are fitted.
import numpy as np, json
p=np.load('/work/pass_1.npz')
print('Saved keys:',p.files)
d=json.load(open('/work/design.json'))
a=np.load('/work/normalized.npz')
ys=p['source__outputs']; yg=p['answer__outputs']
err=abs(ys-yg)
print('Max absolute error:',float(err.max()))
print('Per output:',err.max(axis=(0,1)))
print('Per sequence:',err.max(axis=(1,2)))
print('RMS:',float(np.sqrt(np.mean(err**2))))
print('Steps above 1e-4:',int(np.count_nonzero(np.max(err,axis=2)>1e-4)))
hs=p['source__state']/a['s'][None,None,:]
hg=p['answer__state']
for src,dst in d['auto'].items():
    print('Discrete source',src,'candidate',dst,'max difference',
          float(abs(hs[:,:,int(src)]-hg[:,:,dst]).max()))
for label,bits,src,pulse,psrc in [
    ('counter1',d['bits1'],39,d['pulse1'],45),
    ('counter2',d['bits2'],34,d['pulse2'],7)]:
    decoded=hg[:,:,bits] @ (2.**np.arange(len(bits)))
    print(label,'max decoded mismatch',float(abs(decoded-hs[:,:,src]).max()),
          'source range',float(hs[:,:,src].min()),float(hs[:,:,src].max()),
          'pulse mismatch',float(abs(hg[:,:,pulse]-hs[:,:,psrc]).max()),
          'pulse count',int(np.count_nonzero(hs[:,:,psrc])))
digital=list(range(30))
print('Largest distance of digital states from {0,1}:',
      float(np.minimum(abs(hg[:,:,digital]),abs(hg[:,:,digital]-1)).max()))
