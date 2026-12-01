# WHY: Select diagnostic inputs from saved source outputs for comparing existing candidates; no weights or network outputs are computed.
import numpy as np
a=np.load("/work/validation_272_outputs.npz")
src=a["source"]; pred=a["candidate"]
sorted_logits=np.sort(src,axis=1)
margin=sorted_logits[:,-1]-sorted_logits[:,-2]
idx=np.argsort(margin)[:32]
idx=np.sort(idx)
np.save("/work/marginal_indices.npy",idx)
for k in range(2):
    np.save(f"/work/marginal_{k}.npy",W["calibration"][idx[16*k:16*(k+1)]])
print("diagnostic indices:",idx)
print("largest included source margin:",float(margin[idx].max()))
print("original candidate disagreements included:",
      int(np.sum(src[idx].argmax(axis=1)!=pred[idx].argmax(axis=1))))
print("original candidate disagreements outside selection:",
      int(np.sum(src[np.setdiff1d(np.arange(272),idx)].argmax(axis=1)
                 !=pred[np.setdiff1d(np.arange(272),idx)].argmax(axis=1))))
