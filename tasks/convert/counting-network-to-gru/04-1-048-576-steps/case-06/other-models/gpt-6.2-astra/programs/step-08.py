# WHY: Measure output errors and compare the counter/indicator representations in the saved EXECUTE results.
import numpy as np
with np.load('/work/pass_1.npz') as p:
    err=p['answer__outputs']-p['source__outputs']
    hs=p['source__state']/np.load('/work/scales.npy')
    hg=p['answer__state']
print('max per output',np.max(np.abs(err),axis=(0,1)))
print('overall max',np.max(np.abs(err)),'rms',np.sqrt(np.mean(err*err)))
a=[1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40,12,21,32,8]
g=list(range(18))+[25,33]
print('max error of automaton, flags and pulses',np.max(np.abs(hs[:,:,a]-hg[:,:,g])))
for bits,pulse,M,krow,prow in [(range(18,25),25,85,41,32),(range(26,33),33,109,16,8)]:
    offset=128-M
    val=sum((2**i)*(1-hg[:,:,j] if (offset>>i)&1 else hg[:,:,j]) for i,j in enumerate(bits))-offset
    print('M',M,'decoded counter max discrepancy',np.max(np.abs(val-(hs[:,:,krow]-M*hs[:,:,prow]))),
          'range',val.min(),val.max(),'pulse total',hg[:,:,pulse].sum())
