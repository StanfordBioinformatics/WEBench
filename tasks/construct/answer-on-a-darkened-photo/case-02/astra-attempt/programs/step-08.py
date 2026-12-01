# WHY: Compute class-directed parameter sensitivities to weight channel-compression objectives.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys, numpy as np
sys.path.insert(0,"/work")
from tensor_design import *
a4=P["A4"]+np.eye(96)
mu4=P["m3"]+P["A4"]@P["m3"]+Z["conv4_b"]
s4=sigma_from_mean(mu4,P["m4"])
gate4=ndtr(mu4/s4)
head=(Z["fc2_w"]-Z["fc2_w"].mean(0))@Z["fc1_w"]
d5=head@P["A6"]
d4=d5@P["A5"]
d3=d4@(gate4[:,None]*a4)
d2=d3@P["A3"]
d1=d2@P["A2"]
save={}
for i,d in [(1,d1),(2,d2),(3,d3),(5,d5)]:
    importance=np.sum(d*d,axis=0)
    importance/=importance.mean()
    save[f"D{i}"]=d
    save[f"imp{i}"]=importance
    print(i, "importance quantiles",np.round(np.quantile(importance,[0,.1,.5,.9,1]),3),
          "top channels",np.argsort(-importance)[:12])
print("residual gate range",gate4.min(),gate4.max(),gate4.mean())
np.savez("/work/class_tensor_directions.npz",**save,gate4=gate4,mu4=mu4,s4=s4)
