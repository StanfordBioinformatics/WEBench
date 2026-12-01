# WHY: Evaluate the already-built candidate using saved EXECUTE outputs, including the specified delta-method confidence calculation.
import numpy as np
from pathlib import Path
A=np.load("/work/pass_1.npz"); B=np.load("/work/pass_2.npz"); C=np.load("/work/pass_3.npz")
Y=C["answer__outputs"]
for k,(p,D) in enumerate([("A",A),("B",B)]):
    truth=D[p+"__outputs"]
    for label,sl in [("E",slice(None)),("F",slice(192,256))]:
        t=truth[:,sl]; pred=Y[:,sl,4*k:4*k+4]
        num=((pred-t)**2).sum(axis=(1,2))
        den=((t-t.mean(axis=(0,1)))**2).sum(axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(label+"_"+p,"error",np.sqrt(ratio),"95% upper",np.sqrt(max(0,ratio+1.96*se)),
              "source rms variation",np.sqrt(den.mean()/(t.shape[1]*4)),
              "max abs discrepancy",np.max(np.abs(pred-t)))
    S=np.load("/work/linear_structure.npz")
    h=D[p+"__state"]
    print(p,"constant-gate state max",np.abs(h[:,:,S[p+"_L"]]).max(),
          "RMS",np.sqrt(np.mean(h[:,:,S[p+"_L"]]**2)))
# Save an evaluation-only script for additional independent batches.
code = '''
import numpy as np
def report(truth,pred,label):
    for name,sl in [("E",slice(None)),("F",slice(192,256))]:
        t=truth[:,sl]; y=pred[:,sl]
        n=((y-t)**2).sum(axis=(1,2))
        d=((t-t.mean(axis=(0,1)))**2).sum(axis=(1,2))
        r=n.mean()/d.mean()
        se=np.std(n-r*d,ddof=1)/np.sqrt(len(n))/d.mean()
        print(name+"_"+label,"estimate",float(np.sqrt(r)),
              "upper95",float(np.sqrt(max(0,r+1.96*se))),"n",len(n))
'''
Path("/work/evaluate.py").write_text(code)
