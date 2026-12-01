# WHY: Summarize recorded EXECUTE pass 2 errors and counter agreement, without fitting.
import numpy as np
p=np.load('/work/pass_2.npz')
q=p['source__state']/np.load('/work/canonical.npz')['s']
h=p['answer__state']
d=np.load('/work/design_indices.npz')
err=p['answer__outputs']-p['source__outputs']
print("Maximum error:",np.max(np.abs(err)))
print("Per-output maxima:",np.max(np.abs(err),axis=(0,1)))
print("Per-sequence maxima:",np.max(np.abs(err),axis=(1,2)))
print("RMS:",np.sqrt(np.mean(err**2)))
print("Automaton error:",np.max(np.abs(h[:,:,:12]-q[:,:,d['auto']])))
for name,bits,counter,carry,modulus,outcarry in [
    ('counter24',d['bits24'],6,28,24,19),
    ('counter250',d['bits250'],17,27,250,29),
]:
    got=h[:,:,bits]@(2.0**np.arange(len(bits)))
    expected=q[:,:,counter]-modulus*q[:,:,carry]
    print(name,"count error",np.max(np.abs(got-expected)),
          "carry error",np.max(np.abs(h[:,:,outcarry]-q[:,:,carry])),
          "max source raw count",np.max(q[:,:,counter]))
