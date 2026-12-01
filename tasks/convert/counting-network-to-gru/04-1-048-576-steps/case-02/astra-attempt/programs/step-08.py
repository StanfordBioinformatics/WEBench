# WHY: Analyze already-recorded EXECUTE results; no network is run and no weights are changed.
import numpy as np, json
R=np.load('/work/pass_1.npz');print("Recorded arrays:",R.files)
M=json.load(open('/work/design.json'))
N=np.load('/work/normalized_source.npz')
ys=R['source__outputs'];yg=R['answer__outputs']
e=abs(yg-ys)
print("Output max:",e.max())
print("Max per output:",e.max(axis=(0,1)))
print("Max per sequence:",e.max(axis=(1,2)))
print("RMS:",np.sqrt(np.mean((yg-ys)**2)))
s=R['source__state']/N['scale'][None,None,:]
g=R['answer__state']
print("Automaton max difference:",np.max(abs(g[:,:,:16]-s[:,:,M['auto']])))
for name,src in [('one',2),('start',36),('p1',12),('p2',21)]:
    print(name,"max difference",np.max(abs(g[:,:,M[name]]-s[:,:,src])),
          "source nonzero steps",np.count_nonzero(s[:,:,src]))
for name,src in [('lanes1',33),('lanes2',27)]:
    decoded=g[:,:,M[name]]@np.array(M['decoder'])
    print(name,"decoded error",np.max(abs(decoded-s[:,:,src])),"source range",s[:,:,src].min(),s[:,:,src].max())
for j,(lp,lm,sp,sm) in enumerate([(32,13,1,35),(15,43,38,51),(8,9,29,17)]):
    sv=s[:,:,lp]+s[:,:,sp]-s[:,:,lm]-s[:,:,sm]
    gv=g[:,:,M['holds'][j]]/M['analog_scale']
    print("hold",j,"max difference",np.max(abs(sv-gv)))
