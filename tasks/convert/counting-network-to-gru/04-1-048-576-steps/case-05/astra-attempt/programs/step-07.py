# WHY: Compare recorded EXECUTE results for the already-built source and GRU.
import numpy as np,json
p=np.load("/work/pass_1.npz")
print("keys:",p.files)
ys=p["source__outputs"]; yg=p["answer__outputs"]
err=np.abs(yg-ys)
print("Maximum absolute error:",err.max())
print("Per output:",err.max(axis=(0,1)))
print("Per sequence:",err.max(axis=(1,2)))
print("RMS:",np.sqrt(np.mean((yg-ys)**2)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.any(err>1e-4,axis=2)))
ss=p["source__state"]; gs=p["answer__state"]
can=np.load("/work/canonical.npz")
ssn=ss/can["scale"][None,None,:]
lay=json.load(open("/work/layout.json"))
fsm=np.array(lay["fsm"])
print("FSM reconstruction max error:",
      np.max(np.abs((gs[:,:,:16]+gs[:,:,lay["Q"],None])/2-ssn[:,:,fsm])))
for name,sourceidx in [("START",51),("P1",6),("P2",47)]:
    gi=lay[name]
    print(name, "exact equality:",np.array_equal(gs[:,:,gi],ssn[:,:,sourceidx]),
          "source nonzero count:",np.count_nonzero(ssn[:,:,sourceidx]))
for name,ci,pi,M in [("C1",25,6,77),("C2",43,47,95)]:
    residual=ssn[:,:,ci]-M*ssn[:,:,pi]
    deficit=residual-gs[:,:,lay[name]]/lay["step"]
    print(name,"observed scaled-count deficit range:",deficit.min(),deficit.max(),
          "largest source residual:",residual.max())
print("Last-step analogue register errors:")
for reg,plus in [("R0",(42,7,46,39)),("R1",(27,40,10,22)),("R2",(38,33,17,32))]:
    a,b,c,d=plus
    sr=ssn[:,:,a]+ssn[:,:,b]-ssn[:,:,c]-ssn[:,:,d]
    print(reg,np.max(np.abs(gs[:,:,lay[reg]]/lay["eps"]-sr)))
