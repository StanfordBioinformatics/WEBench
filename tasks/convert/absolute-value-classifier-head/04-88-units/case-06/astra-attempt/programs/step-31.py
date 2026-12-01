# WHY: Summarize existing EXECUTE outputs only; the submitted weights are not modified.
import numpy as np
src=[]; tgt=[]
for i in range(1,26):
    with np.load(f'/work/pass_{i}.npz') as R:
        src.append(R['source__outputs']);tgt.append(R['answer__outputs'])
src=np.concatenate(src);tgt=np.concatenate(tgt)
rel=np.sqrt(np.mean((src-tgt)**2,axis=1))/2.140378189708433
same=(np.argmax(src,axis=1)==np.argmax(tgt,axis=1))
print("vectors",len(rel))
print("relative RMS",np.sqrt(np.mean(rel**2)))
print("relative RMS 95% upper",np.sqrt(np.mean(rel**2)+1.96*np.std(rel**2,ddof=1)/np.sqrt(len(rel))))
print("error quantiles",np.quantile(rel,[0,.5,.9,.95,.99,1]))
print("matching classes",same.sum(),"/",len(same))
print("tail errors above .1",np.sum(rel>.1))
