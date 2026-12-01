
import sys,json
sys.path.insert(0,"/work")
import weight_compress_rescaled as C
reports={}
for members,name in [([0,1,2],"joint"),([0],"member0"),([1],"member1"),([2],"member2")]:
    print("\nBUILD",name,flush=True)
    reports[name]=C.build(members,f"/work/{name}_rescaled.npz")
with open("/work/rescaled_reports.json","w") as f:
    json.dump(reports,f,indent=2)
print("\nCOEFFICIENT-ERROR SUMMARY")
for name,r in reports.items():
    errs=[r[f"c{i}"]["relative_weight_error"] for i in range(1,5)]
    print(name,errs,"sum squared",sum(e*e for e in errs),flush=True)
