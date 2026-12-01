# WHY: Measure the fixed submission on held-out EXECUTE results; no weight changes or fitting.
import numpy as np
A=np.load("/work/pass_3.npz")["A__outputs"]
B=np.load("/work/pass_4.npz")["B__outputs"]
Y=np.load("/work/pass_5.npz")["answer__outputs"]
lines=[]
for p,target,cols in [("A",A,slice(0,4)),("B",B,slice(4,8))]:
    for label,start in [("E",0),("F",192)]:
        y=target[:,start:];yh=Y[:,start:,cols]
        num=np.sum((yh-y)**2,axis=(1,2))
        den=np.sum((y-y.mean(axis=(0,1),keepdims=True))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        line=f"{label}_{p}: error={np.sqrt(ratio):.10g}; 95% upper={upper:.10g}"
        print(line);lines.append(line)
print("max absolute errors:",np.max(np.abs(Y[:,:,:4]-A)),np.max(np.abs(Y[:,:,4:]-B)))
print("all outputs finite:",np.all(np.isfinite(Y)))
open("/work/validation.txt","w").write("EXECUTE passes 3-5; 16 independently generated length-256 sequences.\n"+"\n".join(lines))
