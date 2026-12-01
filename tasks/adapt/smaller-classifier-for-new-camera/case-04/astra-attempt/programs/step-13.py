# WHY: Verify schema locally and bound all candidate magnitudes over |input|<=100; this is interval analysis, not a network evaluation.
import numpy as np,json
A=np.load("/work/answer.npz")
shapes={
    "c1_w":(16,3,3,3),"c1_b":(16,),
    "c2_w":(32,16,3,3),"c2_b":(32,),
    "c3_w":(64,32,3,3),"c3_b":(64,),
    "c4_w":(64,64,3,3),"c4_b":(64,),
    "fc_w":(8,64),"fc_b":(8,)
}
assert set(A.files)==set(shapes)
for k,s in shapes.items():
    assert A[k].shape==s
    assert A[k].dtype==np.float64
    assert np.isfinite(A[k]).all()
upper=np.full(3,100.,dtype=np.float64)
bounds={}
for n in range(1,5):
    aw=np.abs(A[f"c{n}_w"].astype(np.float32).astype(np.float64))
    ab=np.abs(A[f"c{n}_b"].astype(np.float32).astype(np.float64))
    # Small safety factor exceeds ordinary float32 accumulation-roundoff bounds here.
    upper=1.001*(np.einsum("oiyx,i->o",aw,upper)+ab)
    bounds[f"c{n}"]=float(upper.max())
upper=1.001*(np.abs(A["fc_w"].astype(np.float32).astype(np.float64))@upper+
             np.abs(A["fc_b"].astype(np.float32).astype(np.float64)))
bounds["logits"]=float(upper.max())
assert bounds["logits"]<1e30
print("Conservative absolute magnitude bounds:",bounds)
print("Schema, count, dtype, and coefficient finiteness verified.")
with open("/work/design_report.json") as f:report=json.load(f)
report["domain_magnitude_bounds"]=bounds
with open("/work/design_report.json","w") as f:json.dump(report,f,indent=2)
