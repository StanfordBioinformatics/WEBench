# WHY: Summarize the completed EXECUTE passes without fitting any model or changing any probe.
import numpy as np
outs=[]
for i in range(1,9):
    z=np.load(f'/work/pass_{i}.npz')
    print('pass',i,'keys',z.files) if i==1 else None
    key=[k for k in z.files if 'outputs' in k][0]
    a=z[key]
    outs.append(a.reshape(16,16))
a=np.stack(outs)
pred=a.argmax(2)
print('Intended drawing label: win count; average own logit; average margin; most common responses')
for j in range(16):
    other=a[:,j,:].copy();other[:,j]=-np.inf
    hist=np.bincount(pred[:,j],minlength=16)
    print(j,int(np.sum(pred[:,j]==j)),round(a[:,j,j].mean(),3),
          round((a[:,j,j]-other.max(1)).mean(),3),
          [(int(k),int(hist[k])) for k in np.argsort(-hist)[:3] if hist[k]])
print('Unit 0 minus unit 1 on Basset drawings:',np.round(a[:,0,0]-a[:,0,1],3))
print('Unit 2 minus unit 6 on Bengal drawings:',np.round(a[:,2,2]-a[:,2,6],3))
np.save('/work/portrait_logits.npy',a)
