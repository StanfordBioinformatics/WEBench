# WHY: Compare outputs already returned by EXECUTE; no network evaluation or weight fitting.
import numpy as np
P=np.load('/work/pass_1.npz')
print('Saved result keys:',P.files)
a=P['A__outputs']; b=P['B__outputs']; y=P['answer__outputs']
for name,reference,candidate in [('A',a,y[:,:9]),('B',b,y[:,9:])]:
    print(name,
          'maximum absolute logit error:',float(np.max(np.abs(reference-candidate))),
          'prediction matches:',int(np.sum(np.argmax(reference,axis=1)==np.argmax(candidate,axis=1))),
          'of',len(reference))
