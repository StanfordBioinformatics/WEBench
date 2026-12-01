# WHY: Analyze EXECUTE results without choosing or fitting any weights.
import numpy as np,json
p=np.load('/work/pass_1.npz')
print('Saved keys:',p.files)
y=p['source__outputs']; yh=p['answer__outputs']
err=np.abs(y-yh)
print('Maximum absolute output errors:',err.max(axis=(0,1)))
print('Maximum per sequence:',err.max(axis=(1,2)))
print('RMS:',np.sqrt(np.mean(err**2)),'violating steps:',np.count_nonzero(np.any(err>1e-4,axis=2)))
s=np.load('/work/normalized.npz')['scale']
hs=p['source__state']/s
hg=p['answer__state']; d=json.load(open('/work/design.json'))
m={int(k):v for k,v in d['source_map'].items()}
print('Automaton/startup state error:',max(np.max(np.abs(hs[:,:,j]-hg[:,:,i])) for j,i in m.items()))
for k,cs,ps in [(1,39,45),(2,34,7)]:
    bits=d[f'bits{k}']; pulse=d[f'p{k}']
    represented=hg[:,:,bits]@(2.**np.arange(len(bits)))
    print('Counter',k,'state error',np.max(np.abs(represented-hs[:,:,cs])),
          'pulse error',np.max(np.abs(hg[:,:,pulse]-hs[:,:,ps])),
          'observed source pulses',np.sum(hs[:,:,ps]),
          'maximum count',hs[:,:,cs].max())
hold_sources=[hs[:,:,12]+hs[:,:,41]-hs[:,:,9]-hs[:,:,38],
              hs[:,:,30]+hs[:,:,6]-hs[:,:,13]-hs[:,:,35],
              hs[:,:,15]+hs[:,:,43]-hs[:,:,47]-hs[:,:,3]]
for i,target in zip(d['holds'],hold_sources):
    print(d['names'][i], 'error',np.max(np.abs(hg[:,:,i]/d['scale']-target)))
digital=list(range(14))+list(range(26,42))
print('Observed digital values:',np.unique(hg[:,:,digital]))
