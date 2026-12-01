# WHY: Compare two fixed candidates using cached EXECUTE outputs, then copy the chosen candidate unchanged.
import numpy as np, shutil
N=2.6455384546558784
y=np.concatenate([np.load("/work/cached_source117.npy")]+
                 [np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in [32,33]])
old=np.concatenate([np.load("/work/cached_answer117.npy")]+
                   [np.load(f"/work/pass_{p}.npz")["answer__outputs"] for p in [32,33]])
new=np.concatenate([np.load(f"/work/pass_{p}.npz")["moment_mass__outputs"] for p in range(34,43)])
for name,h in [("tensor_a1",old),("moment_mass",new)]:
    r=np.mean((h-y)**2,axis=1)
    print(name,"n",len(y),"RMS/N",np.sqrt(r.mean())/N,
          "RMS upper/N",np.sqrt(r.mean()+1.96*r.std(ddof=1)/np.sqrt(len(r)))/N,
          "class disagreements",int(np.sum(h.argmax(1)!=y.argmax(1))),
          "max e/N",np.sqrt(r.max())/N,
          "tail count",int(np.sum(r>(.1*N)**2)))
np.savez("/work/comparison133.npz",source=y,tensor_a1=old,moment_mass=new)
shutil.copyfile("/work/moment_mass.npz","/work/answer.npz")
print("Copied moment_mass unchanged to answer.npz")
