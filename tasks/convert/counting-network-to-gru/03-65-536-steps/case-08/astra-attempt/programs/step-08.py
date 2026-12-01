# WHY: Compare outputs and corresponding recorded states from EXECUTE pass 1; no fitting.
import numpy as np
p=np.load('/work/pass_1.npz')
print("Saved arrays:",p.files)
err=p['answer__outputs']-p['source__outputs']
print("Max error per output:",np.max(np.abs(err),axis=(0,1)))
print("Max error per sequence:",np.max(np.abs(err),axis=(1,2)))
print("RMS:",np.sqrt(np.mean(err**2)))
s=np.load('/work/canonical.npz')['s']
q=p['source__state']/s
h=p['answer__state']
d=np.load('/work/design_indices.npz')
print("Automaton state error:",np.max(np.abs(h[:,:,:12]-q[:,:,d['auto']])))
for name, bits, counter, carry, modulus, outcarry in [
    ('counter24',d['bits24'],6,28,24,19),
    ('counter250',d['bits250'],17,27,250,29),
]:
    got=h[:,:,bits] @ (2.0**np.arange(len(bits)))
    expected=q[:,:,counter]-modulus*q[:,:,carry]
    print(name,"count error",np.max(np.abs(got-expected)),
          "carry error",np.max(np.abs(h[:,:,outcarry]-q[:,:,carry])),
          "source carries",np.sum(q[:,:,carry]),
          "max raw count",np.max(q[:,:,counter]))
a=float(d['scale'])
source_parts=np.stack([
    q[:,:,35]-q[:,:,16], q[:,:,0]-q[:,:,12],
    q[:,:,4]-q[:,:,20], q[:,:,3]-q[:,:,13],
    q[:,:,38]-q[:,:,15],
    q[:,:,10]+q[:,:,36]-q[:,:,34]-q[:,:,19],
    q[:,:,1]+q[:,:,2]-q[:,:,22]-q[:,:,26],
    q[:,:,33]+q[:,:,11]-q[:,:,23]-q[:,:,24],
],axis=-1)
print("Delay/read/hold errors:",np.max(np.abs(h[:,:,30:38]/a-source_parts),axis=(0,1)))
