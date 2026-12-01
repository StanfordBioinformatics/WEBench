# WHY: Analyze stored EXECUTE results for the already-built candidate; no weights or choices are changed.
import numpy as np
r=np.load('/work/pass_1.npz'); t=np.load('/work/pass_2.npz')
plan=np.load('/work/packing_plan.npz')
coff=0
for branch,p in enumerate(['A','B']):
    C=plan[p+'_C']; H=plan[p+'_H']
    orig=r[p+'__outputs']; orig=orig-orig.mean(1,keepdims=True)
    pred=t['answer__outputs'][:,branch*8:(branch+1)*8]
    pred=pred-pred.mean(1,keepdims=True)
    delta=pred-orig
    print(p,'centered logit RMSE',np.sqrt(np.mean(delta**2)),
          'maxabs',np.max(abs(delta)),
          'argmax matches',np.sum(orig.argmax(1)==pred.argmax(1)),'/ 8')
    print(' per-image RMSE',np.round(np.sqrt(np.mean(delta**2,axis=1)),5))
    print(' source predictions',orig.argmax(1),'merged predictions',pred.argmax(1))
    convdiff=t['answer__conv6'][:,coff:coff+len(C)]-r[p+'__conv6'][:,C]
    hdiff=t['answer__fc1'][:,branch*64:branch*64+62]-r[p+'__fc1'][:,H]
    print(' retained conv6 maxabs diff',np.max(abs(convdiff)))
    print(' retained fc1 RMSE/maxabs',np.sqrt(np.mean(hdiff**2)),np.max(abs(hdiff)))
    print(' centered original logits',np.round(orig,3))
    print(' centered merged logits',np.round(pred,3))
    coff+=len(C)
