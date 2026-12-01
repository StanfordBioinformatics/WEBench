# WHY: Summarize fixed-candidate validation results from EXECUTE passes 1–3.
import numpy as np,json
layout=json.load(open('/work/layout.json'))
scales=np.load('/work/canonical.npz')['scales']
global_max=0.
squared_error=0.
nvalues=0
for k in [1,2,3]:
    p=np.load(f'/work/pass_{k}.npz')
    diff=p['answer__outputs']-p['source__outputs']
    err=np.abs(diff)
    hs=p['source__state']/scales
    ha=p['answer__state']
    auto_error=max(
        np.max(np.abs(hs[:,:,int(old)]-ha[:,:,new]))
        for old,new in layout['automaton'].items())
    pulse_error=np.max(np.abs(hs[:,:,45]-ha[:,:,layout['pulse']]))
    print(f'PASS {k}')
    print('  maximum:',err.max(),'per output:',err.max(axis=(0,1)))
    print('  per sequence:',err.max(axis=(1,2)))
    print('  prefix 256:',err[:,:256].max(),'prefix 4096:',err.max())
    print('  RMS:',np.sqrt(np.mean(diff**2)))
    print('  failing steps:',np.count_nonzero(np.max(err,axis=2)>1e-4))
    print('  automaton error:',auto_error,'pulse error:',pulse_error)
    print('  pulse counts:',np.sum(hs[:,:,45],axis=1))
    print('  second-counter maximum:',np.max(hs[:,:,34]),
          'second-counter pulse maximum:',np.max(hs[:,:,7]))
    global_max=max(global_max,float(err.max()))
    squared_error+=np.sum(diff**2)
    nvalues+=diff.size
print('ALL 24 sequences: maximum',global_max,'RMS',np.sqrt(squared_error/nvalues))
with open('/work/validation_summary.txt','w') as f:
    f.write(f'EXECUTE passes 1-3: 24 sequences of length 4096.\n'
            f'Maximum absolute output error: {global_max:.17g}\n'
            f'RMS: {np.sqrt(squared_error/nvalues):.17g}\n'
            'Weights constructed analytically; no behavioral fitting or revisions.\n')
