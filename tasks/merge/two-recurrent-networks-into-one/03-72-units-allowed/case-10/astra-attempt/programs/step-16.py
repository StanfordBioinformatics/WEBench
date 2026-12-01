# WHY: Summarize only saved EXECUTE outputs using the grading formula, and verify the submitted artifact remains the original weight-only construction.
import numpy as np
P=[np.load(f'/work/pass_{i}.npz') for i in range(1,9)]
yh=np.concatenate([p['answer__outputs'] for p in P])
summary={}
for j,name in enumerate(['A','B']):
    y=np.concatenate([p[name+'__outputs'] for p in P])
    for label,sl in [('E',slice(None)),('F',slice(192,256))]:
        a=y[:,sl]; e=yh[:,sl,4*j:4*j+4]-a
        mu=a.mean(axis=(0,1),keepdims=True)
        num=np.sum(e**2,axis=(1,2))
        den=np.sum((a-mu)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0.,ratio+1.96*se))
        summary[label+'_'+name]=np.array([np.sqrt(ratio),upper])
        print(label+'_'+name,'estimate',np.sqrt(ratio),'95% upper',upper)
A=np.load('/work/answer.npz'); B=np.load('/work/shared_linear.npz')
print('Sequences:',len(yh),'length:',yh.shape[1])
print('Unchanged since construction:',all(np.array_equal(A[k],B[k]) for k in A.files))
print('Finite float64 tensors:',all(A[k].dtype==np.float64 and np.all(np.isfinite(A[k])) for k in A.files))
print('Maximum parameter magnitude:',max(np.max(np.abs(A[k])) for k in A.files))
np.savez('/work/validation_summary.npz',**summary)
