
import ctypes, mmap, struct, numpy as np
def build(target, output_index=3192):
    def deps(n,s):
        if n in s:return
        s.add(n)
        if n>=624:
            for k in [n-227,n-624,n-623]:deps(k,s)
    nodes=set();deps(output_index+624,nodes)
    constants=[]
    def const(v):
        p=32*len(constants)
        constants.append(np.repeat(np.uint32(v),8) if np.isscalar(v) else np.asarray(v,dtype=np.uint32))
        return p
    lanes=const(np.arange(8,dtype=np.uint32)); factor=const(1812433253)
    msb=const(0x80000000); lower=const(0x7fffffff); magic=const(0x9908b0df)
    t1=const(0x9d2c5680);t2=const(0xefc60000);mask=const(0xffffff);targ=const(target)
    imax=max(k for k in nodes if k<624)
    inds={i:const(i) for i in range(1,imax+1)}
    loc={n:const(0) for n in sorted(nodes)}
    code=bytearray()
    def emit(s):code.extend(bytes.fromhex(s))
    def disp(prefix,p):emit(prefix);code.extend(struct.pack('<i',p))
    def patch(p,d):code[p:p+4]=struct.pack('<i',d-(p+4))
    emit('49 89 f8 4c 8d 0c 37 49 89 d2 48 89 cf 45 31 db')
    loop=len(code)
    emit('44 89 c0 c5 f9 6e c0 c4 e2 7d 58 c0')
    disp('c5 fd fe 87',lanes)
    if 0 in loc:disp('c5 fe 7f 87',loc[0])
    for i in range(1,imax+1):
        emit('c5 f5 72 d0 1e c5 fd ef c1')
        disp('c4 e2 7d 40 87',factor)
        disp('c5 fd fe 87',inds[i])
        if i in loc:disp('c5 fe 7f 87',loc[i])
    for n in sorted(k for k in nodes if k>=624):
        disp('c5 fe 6f 87',loc[n-624])
        disp('c5 fe 6f 8f',loc[n-623])
        disp('c5 fd db 87',msb)
        disp('c5 f5 db 8f',lower)
        emit('c5 fd eb c1 c5 e5 72 f0 1f c5 e5 72 e3 1f c5 fd 72 d0 01')
        disp('c5 e5 db 9f',magic)
        emit('c5 fd ef c3')
        disp('c5 fd ef 87',loc[n-227])
        disp('c5 fe 7f 87',loc[n])
    emit('c5 f5 72 d0 0b c5 fd ef c1 c5 f5 72 f0 07')
    disp('c5 f5 db 8f',t1)
    emit('c5 fd ef c1 c5 f5 72 f0 0f')
    disp('c5 f5 db 8f',t2)
    emit('c5 fd ef c1 c5 f5 72 d0 12 c5 fd ef c1')
    disp('c5 fd db 87',mask);disp('c5 fd 76 87',targ)
    emit('c5 fd d7 c0 85 c0 0f 84'); skip=len(code);code.extend(b'\0'*4)
    emit('4f 89 04 da 49 ff c3')
    patch(skip,len(code))
    emit('49 83 c0 08 4d 39 c8 0f 82');back=len(code);code.extend(b'\0'*4);patch(back,loop)
    emit('4c 89 d8 c5 f8 77 c3')
    memory=mmap.mmap(-1,len(code),prot=mmap.PROT_READ|mmap.PROT_WRITE|mmap.PROT_EXEC)
    memory.write(code)
    fn=ctypes.CFUNCTYPE(ctypes.c_uint64,ctypes.c_uint64,ctypes.c_uint64,ctypes.c_void_p,ctypes.c_void_p)(
        ctypes.addressof(ctypes.c_char.from_buffer(memory)))
    template=np.concatenate(constants).astype(np.uint32)
    return fn,memory,template,bytes(code)
