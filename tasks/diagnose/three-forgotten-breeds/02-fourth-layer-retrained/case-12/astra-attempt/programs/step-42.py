# WHY: Summarize the completed fixed probes and write the inferred three-breed mask.
import numpy as np
from scipy.special import softmax
body=np.concatenate([np.load(f'/work/pass_{k}.npz')['source__outputs']
                     for k in range(17,25)]).reshape(-1,16)
p=softmax(body,axis=1)
print('Whole-body probes: unit, wins, maximum probability')
for j in range(16):
    print(j,int(np.sum(body.argmax(1)==j)),round(float(p[:,j].max()),4))
mask=np.zeros(16,dtype=np.float64)
mask[[6,13,14]]=1.0
np.savez('/work/answer.npz',mask=mask)
print('Submitted-mask design:',mask)
print('Breeds: Great Pyrenees; Scottish Terrier; Shiba Inu.')
