# WHY: Build and verify a fast, weight-only initialization-correlation calculation.
# The native routine implements the standard MT19937 seed recurrence and its first
# 227 outputs, then takes their dot product with a supplied vector of stored weights.
import numpy as np, ctypes, mmap, struct, platform
assert platform.machine().lower() in ("x86_64","amd64")
code = r'''
import numpy as np, ctypes, mmap, struct
class Builder:
    def __init__(self): self.b=bytearray(); self.labels={}; self.fix=[]
    def put(self,s): self.b.extend(bytes.fromhex(s))
    def label(self,s): self.labels[s]=len(self.b)
    def jnz(self,s):
        self.put("0f85"); self.fix.append((len(self.b),s)); self.b.extend(b"\0"*4)
    def finish(self):
        for p,s in self.fix: self.b[p:p+4]=struct.pack("<i",self.labels[s]-p-4)
        return bytes(self.b)
def build():
    a=Builder()
    a.put("66 41 0f6f 51 10") # multiplier
    a.put("66 41 0f6f 71 20") # vector of ones
    a.label("outer")
    a.put("66 0f6e c7 66 0f70 c0 00 66 41 0ffe 01") # four consecutive seeds
    a.put("66 0f6f de") # recurrence index = 1
    a.put("f3 41 0f7f 00 4d 89 c2 49 83 c2 10")
    a.put("b8"); a.b.extend(struct.pack("<I",227))
    def recur():
        a.put("66 0f6f c8 66 0f72 d1 1e 66 0fef c1")
        a.put("66 0f38 40 c2 66 0ffe c3 66 0ffe de")
    a.label("save")
    recur()
    a.put("f3 41 0f7f 02 49 83 c2 10 ff c8"); a.jnz("save")
    a.put("b8"); a.b.extend(struct.pack("<I",169))
    a.label("skip")
    recur()
    a.put("ff c8"); a.jnz("skip")
    a.put("4d 89 c2 49 89 d3 66 0fef e4")
    a.put("b8"); a.b.extend(struct.pack("<I",227))
    a.label("outputs")
    recur()
    # Twist mt[j], mt[j+1], mt[j+397].
    a.put("f3 41 0f6f 3a 66 41 0fdb 79 30")
    a.put("f3 41 0f6f 4a 10 66 41 0fdb 49 40 66 0feb f9")
    a.put("66 0f6f cf 66 0f72 d1 01 66 0fef c8")
    a.put("66 0fdb fe 66 41 0f38 40 79 50 66 0fef cf")
    # Standard tempering.
    a.put("66 0f6f f9 66 0f72 d7 0b 66 0fef cf")
    a.put("66 0f6f f9 66 0f72 f7 07 66 41 0fdb 79 60 66 0fef cf")
    a.put("66 0f6f f9 66 0f72 f7 0f 66 41 0fdb 79 70 66 0fef cf")
    a.put("66 0f6f f9 66 0f72 d7 12 66 0fef cf")
    # PyTorch float-uniform conversion uses the low 24 bits.
    a.put("66 41 0fdb 89 80000000 0f5b c9")
    a.put("f3 41 0f10 3b 0fc6 ff 00 0f59 cf 0f58 e1")
    a.put("49 83 c2 10 49 83 c3 04 ff c8"); a.jnz("outputs")
    a.put("0f11 21 48 83 c1 10 83 c7 04 83 ee 04"); a.jnz("outer")
    a.put("c3")
    return a.finish()
RAW=build()
MEM=mmap.mmap(-1,len(RAW),prot=mmap.PROT_READ|mmap.PROT_WRITE|mmap.PROT_EXEC)
MEM.write(RAW)
FUNC=ctypes.CFUNCTYPE(None,ctypes.c_uint32,ctypes.c_uint32,
                     ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p)(
                     ctypes.addressof(ctypes.c_char.from_buffer(MEM)))
CONST=np.array([[0,1,2,3]]+[[v]*4 for v in
    [1812433253,1,0x80000000,0x7fffffff,0x9908b0df,0x9d2c5680,0xefc60000,0xffffff]],
    dtype=np.uint32)
def scores(start,n,target):
    assert n>0 and n%4==0
    target=np.ascontiguousarray(target,dtype=np.float32)
    assert target.shape==(227,)
    out=np.empty(n,np.float32);work=np.empty((228,4),np.uint32)
    FUNC(start,n,target.ctypes.data,out.ctypes.data,work.ctypes.data,CONST.ctypes.data)
    return out
'''
open("/work/seedscore.py","w").write(code)
ns={};exec(compile(code,"/work/seedscore.py","exec"),ns)
t=W["W1"].ravel()[:227].copy();t-=t.mean()
s=ns["scores"](0,32,t)
ref=[]
for seed in range(32):
    r=np.random.RandomState(seed).randint(0,2**32,size=227,dtype=np.uint32)&np.uint32(0xffffff)
    ref.append(r.astype(float)@t)
ref=np.array(ref)
err=np.max(abs(s-ref))/np.max(abs(ref))
print("native/reference relative discrepancy",err)
print("first scores",s[:5],ref[:5])
assert err<1e-5
np.save("/work/seedscore_target.npy",t)
