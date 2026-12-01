# WHY: Choose a computational batch size for the validated weight-only PRNG search.
import numpy as np,time
exec(open("/work/seed_math.py").read())
target=np.load("/work/seed_target.npy")
for batch in [8192,16384,32768,65536,131072,262144]:
    start=time.time()
    total=1048576
    for base in range(0,total,batch):
        z=partial_scores(np.arange(base,base+batch,dtype=np.uint32),target)
    print("batch",batch,"seconds/million",time.time()-start)
a=np.asarray(W["conv1_w"]).reshape(32,45)
print("First filter RGB cosine matrix:")
print(np.round((a[0].reshape(3,15)@a[0].reshape(3,15).T)/
      np.outer(np.linalg.norm(a[0].reshape(3,15),axis=1),
               np.linalg.norm(a[0].reshape(3,15),axis=1)),3))
