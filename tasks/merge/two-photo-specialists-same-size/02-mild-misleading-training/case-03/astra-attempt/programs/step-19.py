# WHY: Check the fixed candidate's packing and summarize EXECUTE results; no weight fitting or tuning.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
src=np.load("/work/pass_1.npz")
cand=np.load("/work/pass_3.npz")
plan=np.load("/work/block_plan.npz")
for t,s in enumerate(["A","B"]):
    sl=slice(64*t,64*(t+1)); ol=slice(8*t,8*(t+1))
    a=src[s+"__outputs"]; b=cand["block_merge__outputs"][:,ol]
    da=(b-b.mean(1,keepdims=True))-(a-a.mean(1,keepdims=True))
    print(s,"exact pooled packing max difference",
          np.max(np.abs(cand["block_merge__pooled"][:,sl]-src[s+"__pooled"][:,plan[s+"_conv6"]])))
    print(s,"source argmax",a.argmax(1),"candidate argmax",b.argmax(1))
    print(s,"centered logit RMS",np.sqrt(np.mean(da**2)),"max",np.max(np.abs(da)))
    print(s,"source logits\n",a)
    print(s,"candidate logits\n",b)
    print(s,"selected fc1 max difference",
          np.max(np.abs(cand["block_merge__fc1"][:,sl]-src[s+"__fc1"][:,plan[s+"_fc1"]])))
