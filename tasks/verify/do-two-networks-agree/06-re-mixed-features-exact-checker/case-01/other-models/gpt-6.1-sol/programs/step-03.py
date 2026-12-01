# WHY: Build an exact algebraic certificate using integer-scaled affine expressions and interval bounds.
import numpy as np, math, time
from pathlib import Path

code = r'''
import numpy as np, math, time
from functools import reduce

D = np.load("/work/weights_copy.npz")
def integerize(arrays):
    shift = max(v.as_integer_ratio()[1].bit_length()-1
                for a in arrays for v in np.unique(a))
    converted = []
    for a in arrays:
        if np.max(np.abs(a))*2.0**shift < 2.0**62:
            converted.append(np.ldexp(a, shift).astype(np.int64).astype(object))
        else:
            converted.append(np.array([int(v.as_integer_ratio()[0]) *
                 (2**shift//v.as_integer_ratio()[1]) for v in a.flat],
                 dtype=object).reshape(a.shape))
    return converted, shift

def bounds(row, upper):
    lo = hi = int(row[0])
    for j in range(1,17):
        v = abs(int(row[j]))
        lo -= v; hi += v
    for j in range(17,len(row)):
        v = int(row[j])
        if v >= 0: hi += v*upper[j]
        else: lo += v*upper[j]
    return lo,hi

def primitive(row):
    g = 0
    for v in row:
        g = math.gcd(g, int(v))
    return tuple(int(v)//g for v in row), g

def run():
    t0 = time.time()
    H = {n: np.zeros((256,17),dtype=object) for n in "AB"}
    for n in "AB":
        H[n] = np.zeros((16,17),dtype=object)
        H[n][:,1:] = np.eye(16,dtype=object)
    hshift = 0
    upper = [1]*17
    kinds = {n: np.zeros((3,256)) for n in "AB"}
    groups = {n: np.zeros((3,256)) for n in "AB"}
    scales = {n: np.ones((3,256)) for n in "AB"}
    info = []
    for l in range(1,4):
        arrays = [D[f"{n}_{k}{l}"] for n in "AB" for k in ["W","b"]]
        vals, wshift = integerize(arrays)
        zshift = hshift+wshift
        Z = {}
        for ni,n in enumerate("AB"):
            wi,bi = vals[2*ni:2*ni+2]
            Z[n] = wi @ H[n]
            Z[n][:,0] += bi * 2**hshift
        defs = []; u=[]; gd={}
        layer_rows=[]
        for n in "AB":
            ninfo=[]
            for i,row in enumerate(Z[n]):
                lo,hi = bounds(row,upper)
                if hi <= 0:
                    kind=0; group=0; sc=1.0
                elif lo >= 0:
                    kind=1; group=0; sc=1.0
                else:
                    kind=2
                    key,g = primitive(row)
                    if key not in gd:
                        group = len(defs); gd[key]=group; defs.append(key)
                        u.append(max(0,bounds(key,upper)[1]))
                    group=gd[key]
                    sc=math.ldexp(float(g),-zshift)
                    if not (1e-12<=sc<=1e12):
                        raise ValueError(("scale range",l,n,i,sc))
                kinds[n][l-1,i]=kind
                groups[n][l-1,i]=group
                scales[n][l-1,i]=sc
                ninfo.append((lo,hi))
            print("Layer",l,n,"kind counts",np.bincount(kinds[n][l-1].astype(int),minlength=3).tolist(),
                  "scale range",scales[n][l-1].min(),scales[n][l-1].max(),flush=True)
            layer_rows.append(ninfo)
        width=len(upper)
        nextH={}
        for n in "AB":
            h=np.zeros((256,width+len(defs)),dtype=object)
            for i in range(256):
                kind=int(kinds[n][l-1,i])
                if kind==1: h[i,:width]=Z[n][i]
                elif kind==2:
                    key,g=primitive(Z[n][i])
                    h[i,width+int(groups[n][l-1,i])]=g
            nextH[n]=h
        H=nextH; hshift=zshift
        info.append(dict(Z=Z, shift=zshift, old_upper=upper.copy(), defs=defs,
                         bounds=layer_rows, start=width, u=u))
        upper += u
        print("Layer",l,"groups",len(defs),"width",len(upper),"denom exponent",hshift,
              "elapsed",time.time()-t0,flush=True)
    vals,wshift=integerize([D[f"{n}_{k}4"] for n in "AB" for k in ["W","b"]])
    Y={}
    for ni,n in enumerate("AB"):
        wi,bi=vals[2*ni:2*ni+2]
        Y[n]=(wi@H[n])[0]
        Y[n][0] += int(bi[0])*2**hshift
    residual=Y["A"]-Y["B"]
    print("Output denominator exponent",hshift+wshift)
    nz=[(i,int(v)) for i,v in enumerate(residual) if v]
    print("Output residual nonzero coefficients:",nz)
    print("Total elapsed",time.time()-t0,flush=True)
    import pickle
    with open("/work/symbolic.pkl","wb") as f:
        pickle.dump(dict(info=info, H=H, hshift=hshift, upper=upper, Y=Y,
                         yshift=hshift+wshift, residual=residual),f)
    out=dict(verdict=np.array([float(not nz)]), x=np.zeros(16))
    for n,key in [("A","a"),("B","b")]:
        out[key+"_kind"]=kinds[n]
        out[key+"_group"]=groups[n]
        out[key+"_scale"]=scales[n]
    np.savez("/work/answer.npz",**out)
if __name__=="__main__":
    run()
'''
Path("/work/certify.py").write_text(code)
exec(compile(code,"/work/certify.py","exec"))
