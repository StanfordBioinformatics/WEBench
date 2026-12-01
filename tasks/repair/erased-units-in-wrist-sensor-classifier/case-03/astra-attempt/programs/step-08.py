# WHY: Reproduce candidate MT19937 initialization streams and compare them with surviving weights only.
import numpy as np, time
z=np.load("/work/weights.npz")
shapes=[("W1",(320,96),96),("b1",(320,),96),
        ("W2",(16,320),320),("b2",(16,),320),
        ("W3",(320,16),16),("b3",(320,),16),
        ("W4",(40,320),320),("b4",(40,),320)]
# PyTorch CPU float uniforms use the low 24 bits of each MT19937 output.
for seed in [0,42]:
    raw=np.random.RandomState(seed).randint(0,2**32,size=1,dtype=np.uint32)
    print("stream check",seed,float((raw[0]&np.uint32(0xffffff))/2**24))
target=z["W3"].ravel()
target=target-target.mean()
target/=np.linalg.norm(target)
best=[]
start=time.time()
seeds=list(range(10000))+[12345,123456,1234567,31415,314159,54321,65536,8675309,20240,20250,20260,20240101,20250101,20260101]
for seed in seeds:
    rs=np.random.RandomState(seed)
    raw=rs.randint(0,2**32,size=41296,dtype=np.uint32)[36176:]
    f=(raw & np.uint32(0xffffff)).astype(float)/2**24-.5
    f-=f.mean()
    score=f@target/np.linalg.norm(f)
    if len(best)<12 or score>best[-1][0]:
        best=sorted(best+[(score,seed)],reverse=True)[:12]
print("best",best,"seconds",time.time()-start)
score,seed=best[0]
raw=np.random.RandomState(seed).randint(0,2**32,size=54456,dtype=np.uint32)
u=(raw&np.uint32(0xffffff)).astype(float)/2**24
init={}; pos=0
for name,shape,fan in shapes:
    n=np.prod(shape)
    bound=np.float32(1/np.sqrt(fan))
    init[name]=((u[pos:pos+n]*float(np.float32(2*bound)))-float(bound)).astype(np.float32).astype(float).reshape(shape)
    pos+=n
np.savez("/work/init_best.npz",**init,seed=np.array(seed),score=np.array(score))
C=z["W3"]; c=z["b3"]
dead=np.flatnonzero(np.all((np.abs(C)<=.25)&(C*2**25==np.round(C*2**25)),axis=1)
                    & (np.abs(c)<=.25)&(c*2**25==np.round(c*2**25)))
print("possibly exactly untrained W3 rows",len(dead),dead)
np.save("/work/init_dead_rows.npy",dead)
