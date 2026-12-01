import numpy as np
def temper(z):
    z=z.copy()
    z^=z>>np.uint32(11); z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
    z^=(z<<np.uint32(15))&np.uint32(0xefc60000); z^=z>>np.uint32(18)
    return z
def twist(s):
    for lo,hi,off in [(0,227,397),(227,454,-227),(454,623,-227)]:
        y=(s[lo:hi]&np.uint32(0x80000000))|(s[lo+1:hi+1]&np.uint32(0x7fffffff))
        s[lo:hi]=s[lo+off:hi+off]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
    y=(s[623]&np.uint32(0x80000000))|(s[0]&np.uint32(0x7fffffff))
    s[623]=s[396]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
def get_init(seeds,idx):
    s=np.empty((624,len(seeds)),dtype=np.uint32); s[0]=seeds
    for i in range(1,624):
        p=s[i-1]; s[i]=np.uint32(1812433253)*(p^(p>>np.uint32(30)))+np.uint32(i)
    out=np.empty((len(idx),len(seeds)),dtype=np.uint32)
    for block in range(int(idx.max())//624+1):
        twist(s); sel=(idx//624==block)
        if sel.any(): out[sel]=temper(s[idx[sel]%624])
    return (out&np.uint32(0xffffff)).astype(np.float64)/(2**24)*2/np.sqrt(12)-1/np.sqrt(12)
