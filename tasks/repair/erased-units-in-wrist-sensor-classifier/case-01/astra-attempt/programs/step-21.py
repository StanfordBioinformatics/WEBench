# WHY: Accelerate the verified initialization-only search using AVX2 integer arithmetic.
import numpy as np
assert np._core._multiarray_umath.__cpu_features__["AVX2"]
code=r'''
import numpy as np, ctypes, mmap, struct
class Builder:
    def __init__(self):self.b=bytearray();self.labels={};self.fix=[]
    def put(self,s):self.b.extend(bytes.fromhex(s))
    def label(self,s):self.labels[s]=len(self.b)
    def jnz(self,s):
        self.put("0f85");self.fix.append((len(self.b),s));self.b.extend(b"\0"*4)
    def imm(self,x):self.b.extend(struct.pack("<I",x))
    def op(self,opcode,d,src,rm,pp=1,mp=1,mem=False,disp=0,imm=None):
        # Three-byte VEX: 256-bit, W=0, no index register.
        B=(rm>>3)&1
        self.b.extend([0xc4,0x80|0x40|((1-B)<<5)|mp,((~src&15)<<3)|4|pp,opcode])
        r=rm&7
        if not mem:self.b.append(0xc0|(d<<3)|r)
        elif disp==0:self.b.append((d<<3)|r)
        elif -128<=disp<=127:self.b.extend([0x40|(d<<3)|r,disp&255])
        else:
            self.b.append(0x80|(d<<3)|r);self.b.extend(struct.pack("<i",disp))
        if imm is not None:self.b.append(imm)
    def mov(self,d,rm,disp=0):self.op(0x6f,d,0,rm,pp=2,mem=True,disp=disp)
    def store(self,rm,d,disp=0):self.op(0x7f,d,0,rm,pp=2,mem=True,disp=disp)
    def shift(self,d,s,n,left=False):self.op(0x72,6 if left else 2,d,s,imm=n)
    def finish(self):
        for p,s in self.fix:self.b[p:p+4]=struct.pack("<i",self.labels[s]-p-4)
        return bytes(self.b)
def build():
    a=Builder();a.mov(2,9,32);a.mov(6,9,64)
    a.label("outer")
    a.put("66 0f6e c7");a.op(0x58,0,0,0,mp=2)
    a.op(0xfe,0,0,9,mem=True)
    a.op(0xeb,3,6,6) # copy vector ones
    a.store(8,0);a.put("4d 89 c2 49 83 c2 20")
    a.put("b8");a.imm(227)
    def rec():
        a.shift(1,0,30);a.op(0xef,0,0,1)
        a.op(0x40,0,0,2,mp=2);a.op(0xfe,0,0,3);a.op(0xfe,3,3,6)
    a.label("save");rec();a.store(10,0)
    a.put("49 83 c2 20 ff c8");a.jnz("save")
    a.put("b8");a.imm(169)
    a.label("skip");rec();a.put("ff c8");a.jnz("skip")
    a.put("4d 89 c2 49 89 d3")
    a.op(0xef,4,4,4)
    a.put("b8");a.imm(227)
    a.label("outputs");rec()
    a.mov(7,10);a.op(0xdb,7,7,9,mem=True,disp=96)
    a.mov(1,10,32);a.op(0xdb,1,1,9,mem=True,disp=128)
    a.op(0xeb,7,7,1);a.shift(1,7,1);a.op(0xef,1,1,0)
    a.op(0xdb,7,7,6);a.op(0x40,7,7,9,mp=2,mem=True,disp=160);a.op(0xef,1,1,7)
    a.shift(7,1,11);a.op(0xef,1,1,7)
    a.shift(7,1,7,True);a.op(0xdb,7,7,9,mem=True,disp=192);a.op(0xef,1,1,7)
    a.shift(7,1,15,True);a.op(0xdb,7,7,9,mem=True,disp=224);a.op(0xef,1,1,7)
    a.shift(7,1,18);a.op(0xef,1,1,7)
    a.op(0xdb,1,1,9,mem=True,disp=256);a.op(0x5b,1,0,1,pp=0)
    a.op(0x18,7,0,11,mp=2,mem=True) # broadcast scalar weight
    a.op(0x59,1,1,7,pp=0);a.op(0x58,4,4,1,pp=0)
    a.put("49 83 c2 20 49 83 c3 04 ff c8");a.jnz("outputs")
    a.op(0x11,4,0,1,pp=0,mem=True)
    a.put("48 83 c1 20 83 c7 08 83 ee 08");a.jnz("outer")
    a.put("c5 f8 77 c3");return a.finish()
RAW=build()
MEM=mmap.mmap(-1,len(RAW),prot=mmap.PROT_READ|mmap.PROT_WRITE|mmap.PROT_EXEC);MEM.write(RAW)
FUNC=ctypes.CFUNCTYPE(None,ctypes.c_uint32,ctypes.c_uint32,ctypes.c_void_p,
        ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p)(ctypes.addressof(ctypes.c_char.from_buffer(MEM)))
CONST=np.array([list(range(8))]+[[v]*8 for v in
    [1812433253,1,0x80000000,0x7fffffff,0x9908b0df,0x9d2c5680,0xefc60000,0xffffff]],dtype=np.uint32)
def scores(start,n,target):
    assert n>0 and n%8==0
    target=np.ascontiguousarray(target,dtype=np.float32);assert target.shape==(227,)
    out=np.empty(n,np.float32);work=np.empty((228,8),np.uint32)
    FUNC(start,n,target.ctypes.data,out.ctypes.data,work.ctypes.data,CONST.ctypes.data)
    return out
'''
open("/work/seedscore_avx.py","w").write(code)
ns={};exec(compile(code,"/work/seedscore_avx.py","exec"),ns)
t=np.load("/work/seedscore_target.npy")
out=ns["scores"](100000,32,t)
ref=np.array([((np.random.RandomState(seed).randint(0,2**32,size=227,dtype=np.uint32)
              &np.uint32(0xffffff)).astype(float)@t) for seed in range(100000,100032)])
err=np.max(abs(out-ref))/np.max(abs(ref))
print("AVX/reference discrepancy",err);assert err<1e-5
import time
beg=time.time();out=ns["scores"](0,8388608,t)
print("8M-seed arithmetic seconds",time.time()-beg)
