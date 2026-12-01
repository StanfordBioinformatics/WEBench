# WHY: Analyze EXECUTE results and compare the already-constructed candidate; no weights are fitted or changed.
import numpy as np, json
P=np.load("/work/pass_1.npz")
print("Saved arrays:",P.files)
S=P["source__outputs"]; Y=P["answer__outputs"]
err=np.abs(S-Y)
print("Maximum error:",err.max())
print("Per output:",err.max(axis=(0,1)))
print("Per sequence:",err.max(axis=(1,2)))
print("RMS:",np.sqrt(np.mean((S-Y)**2)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.max(err,axis=2)>1e-4))
A=np.load("/work/canonical.npz")
sh=P["source__state"]/A["s"]
gh=P["answer__state"]
M=json.load(open("/work/design.json"))
fsm={int(k):v for k,v in M["fsm"].items()}
print("Boolean source/GRU mismatch:",
      max(np.max(np.abs(sh[:,:,j]-gh[:,:,i])) for j,i in fsm.items()))
print("First pulse mismatch:",np.max(np.abs(sh[:,:,41]-gh[:,:,M["pulse1"]])))
print("Second pulse mismatch:",np.max(np.abs(sh[:,:,7]-gh[:,:,M["pulse2"]])))
print("Source first/second pulse totals:",sh[:,:,41].sum(),sh[:,:,7].sum())
print("Duplicate-counter spread:",np.max(np.ptp(gh[:,:,M["count2"]],axis=2)))
# Deliberate boundary/sign cases, to be run only with EXECUTE.
x=np.empty((8,4096,3))
x[:,:,:2]=1.
x[0,:,2]=1.; x[1,:,2]=-1.
x[2,:,2]=np.where(np.arange(4096)%2,1.,-1.)
x[3,:,2]=0.
# Hold B under equal signs; other sequences explore unequal signs and switching.
x[4,:,:2]=[-1.,-1.]
x[5,:,:2]=[1.,-1.]
x[6,:,:2]=[-1.,1.]
signs=np.array([[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]])
x[7,:,:2]=signs[np.arange(4096)%4]
x[4:,:,2]=np.linspace(-1.,1.,4096)
np.save("/work/boundary_inputs.npy",x)
