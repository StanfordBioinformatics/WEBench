# WHY: Validate parameter integrity and bound all candidate outputs over input
# boxes. This is interval analysis, not execution on a specific input.
import numpy as np, hashlib
z=np.load("/work/answer.npz")
shapes={
"c1_w":(16,3,3,3),"c1_b":(16,),
"c2_w":(32,16,3,3),"c2_b":(32,),
"c3_w":(48,32,3,3),"c3_b":(48,),
"c4_w":(16,48,1,1),"c4_b":(16,),
"f1_w":(48,1024),"f1_b":(48,),
"f2_w":(10,48),"f2_b":(10,)
}
assert set(z.files)==set(shapes)
for k,shape in shapes.items():
    assert z[k].shape==shape
    assert z[k].dtype==np.float64
    assert np.isfinite(z[k]).all()
    print(k,shape,"maximum absolute coefficient",float(np.max(np.abs(z[k]))))
assert sum(z[k].size for k in z.files)==69434
assert np.array_equal(z["f1_w"][24:36],-z["f1_w"][36:48])
assert np.array_equal(z["f1_b"][24:36],-z["f1_b"][36:48])

def box_bound(radius):
    lo=np.full(3,-radius); hi=np.full(3,radius)
    report=[]
    for layer in range(1,5):
        w=z[f"c{layer}_w"]; b=z[f"c{layer}_b"]
        wp=np.maximum(w,0).sum((2,3))
        wn=np.minimum(w,0).sum((2,3))
        # Padding values must also be included in the interval.
        il=np.minimum(lo,0) if layer<4 else lo
        iu=np.maximum(hi,0) if layer<4 else hi
        nl=wp@il+wn@iu+b
        nu=wp@iu+wn@il+b
        # Outward slack is deliberately far larger than round-off here.
        slack=1e-3*(1+np.maximum(np.abs(nl),np.abs(nu)))
        lo=np.maximum(nl-slack,0)
        hi=np.maximum(nu+slack,0)
        report.append((f"c{layer}",float(hi.max())))
    lo=np.repeat(lo,64); hi=np.repeat(hi,64)
    for name,rectify in [("f1",True),("f2",False)]:
        w=z[name+"_w"]; b=z[name+"_b"]
        wp=np.maximum(w,0); wn=np.minimum(w,0)
        nl=wp@lo+wn@hi+b
        nu=wp@hi+wn@lo+b
        slack=1e-3*(1+np.maximum(np.abs(nl),np.abs(nu)))
        lo=nl-slack; hi=nu+slack
        if rectify:
            lo=np.maximum(lo,0); hi=np.maximum(hi,0)
        report.append((name,float(np.maximum(np.abs(lo),np.abs(hi)).max())))
    return report

for radius in [2.,100.]:
    result=box_bound(radius)
    print("Conservative box bounds for |input| <=",radius,":",result)
    assert max(v for _,v in result)<1e25
print("Parameter integrity passed; bounds are far below float32 overflow.")
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
