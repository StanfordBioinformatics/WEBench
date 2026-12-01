# WHY: Analyze only EXECUTE results and verify the fixed construction's component correspondence.
import numpy as np
p=np.load('/work/pass_1.npz')
print('Fields:',p.files)
ys=p['source__outputs']; yg=p['answer__outputs']
err=np.abs(ys-yg)
print('Maximum absolute error:',err.max())
print('Maxima per output:',err.max(axis=(0,1)))
print('Maxima per sequence:',err.max(axis=(1,2)))
print('RMS:',np.sqrt(np.mean((ys-yg)**2)))
meta=np.load('/work/design_metadata.npz')
s=np.load('/work/canonical_source.npz')['scale']
hs=p['source__state']/s
hg=p['answer__state']
auto=meta['auto']
print('Automaton state max discrepancy:',np.abs(hs[:,:,auto]-hg[:,:,:16]).max())
print('First carry discrepancy:',np.abs(hs[:,:,32]-hg[:,:,26]).max())
print('Second carry discrepancy:',np.abs(hs[:,:,8]-hg[:,:,35]).max())
print('First carry counts:',hs[:,:,32].sum(axis=1))
print('Second carry counts:',hs[:,:,8].sum(axis=1))
a=float(meta['amplitude'])
parts=[
    ('delay',hs[:,:,3]-hs[:,:,2],hg[:,:,38]/a),
    ('readout',hs[:,:,4]-hs[:,:,13],hg[:,:,39]/a),
    ('once',hs[:,:,24]+hs[:,:,28]-hs[:,:,27]-hs[:,:,7],hg[:,:,40]/a),
    ('hold1',hs[:,:,0]+hs[:,:,25]-hs[:,:,36]-hs[:,:,39],hg[:,:,41]/a),
    ('hold2',hs[:,:,15]+hs[:,:,30]-hs[:,:,20]-hs[:,:,19],hg[:,:,42]/a)]
for name,source_part,gru_part in parts:
    print(name,'max discrepancy',np.max(np.abs(source_part-gru_part)))
