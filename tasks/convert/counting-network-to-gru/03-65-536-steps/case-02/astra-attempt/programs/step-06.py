# WHY: Analyze only EXECUTE results; prepare additional test inputs without running a network.
import numpy as np, json
a=np.load("/work/pass_1.npz")
print("Result keys:",a.files)
ys=a["source__outputs"]; yg=a["answer__outputs"]
err=np.abs(ys-yg)
print("Output maxima:",err.max(axis=(0,1)))
print("Sequence maxima:",err.max(axis=(1,2)))
print("RMS:",np.sqrt(np.mean(err**2)))
hs=a["source__state"]; hg=a["answer__state"]
m=json.load(open("/work/design.json"))
sc=np.load("/work/decomposition.npz")["scale"]
print("Automaton discrepancy:",max(np.max(np.abs(hs[:,:,int(j)]/sc[int(j)]-hg[:,:,i]))
                                   for j,i in m["mapping"].items()))
for bits,p,src_count,src_p in [(m["bits1"],m["p1"],33,12),(m["bits2"],m["p2"],27,21)]:
    count=hg[:,:,bits]@2.0**np.arange(len(bits))
    print("Counter",src_count,"discrepancy",np.max(np.abs(count-hs[:,:,src_count]/sc[src_count])),
          "pulse discrepancy",np.max(np.abs(hg[:,:,p]-hs[:,:,src_p]/sc[src_p])),
          "source pulse count",np.sum(hs[:,:,src_p]/sc[src_p]))
digital=hg[:,:,:35]
print("Largest distance from a Boolean:",np.max(np.minimum(abs(digital),abs(digital-1))))
for name,ids in [("hold0",[32,1,13,35]),("hold1",[15,38,43,51]),("hold2",[8,29,9,17])]:
    expected=hs[:,:,ids]@(np.array([1,1,-1,-1])/sc[ids])
    print(name,"normalized discrepancy",np.max(np.abs(expected-hg[:,:,m[name]]/m["scale"])))
T=4096
x=np.empty((8,T,3),dtype=np.float64)
patterns=[[(1,1)],[(1,-1)],[(-1,1)],[(-1,-1)],
          [(1,1),(-1,-1)],[(1,-1),(-1,1)],
          [(1,1),(1,-1),(-1,1),(-1,-1)],
          [(-1,-1),(1,1),(-1,1),(1,-1),(1,1)]]
for i,pat in enumerate(patterns):
    x[i,:,:2]=np.asarray(pat)[np.arange(T)%len(pat)]
x[0,:,2]=1; x[1,:,2]=-1
x[2,:,2]=(-1.0)**np.arange(T)
x[3,:,2]=0
for i in range(4,8): x[i,:,2]=(2*((np.arange(T)*(2*i+1)+i)%128)-127)/128
np.save("/work/stress_inputs.npy",x)
