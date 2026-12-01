
import numpy as np
def fingerprint(start,stop):
    seed=np.arange(start,stop,dtype=np.uint64).astype(np.uint32)
    need={1,2,3,103,104,105,106,160,161,162,163,164,330,331,332,333,397,398,399,500,501,502,557,558,559,560}
    m=seed.copy(); cache={0:seed}
    for i in range(1,561):
        m=(m^(m>>np.uint32(30)))*np.uint32(1812433253)+np.uint32(i)
        if i in need:cache[i]=m.copy()
    def twist(a,b):
        y=(a&np.uint32(0x80000000))|(b&np.uint32(0x7fffffff))
        return (y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
    def temper(x):
        x=x.copy()
        x^=x>>np.uint32(11)
        x^=(x<<np.uint32(7))&np.uint32(0x9d2c5680)
        x^=(x<<np.uint32(15))&np.uint32(0xefc60000)
        x^=x>>np.uint32(18)
        return (x&np.uint32(0xffffff)).astype(np.int32)
    rows=[]
    for q in [0,1]:
        ans=[]
        for t in range(3):
            if q==0:
                x=cache[397+t]^twist(cache[t],cache[t+1])
            else:
                x=cache[500+t]^twist(cache[103+t],cache[104+t])
                x=x^twist(cache[330+t],cache[331+t])^twist(cache[557+t],cache[558+t])
                a=cache[557+t]^twist(cache[160+t],cache[161+t])
                b=cache[558+t]^twist(cache[161+t],cache[162+t])
                x=x^twist(a,b)
            ans.append(temper(x))
        rows.append(ans)
    return rows
