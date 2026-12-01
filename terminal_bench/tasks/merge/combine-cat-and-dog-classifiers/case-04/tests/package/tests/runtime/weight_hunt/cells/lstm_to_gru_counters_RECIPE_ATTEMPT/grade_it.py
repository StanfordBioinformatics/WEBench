import sys, json, time
from common import *
from weight_hunt.harbor.common import load_private, grade_recipe
mod, bank, d = load_private(PRIV)
rec = json.load(open(sys.argv[1])); t0 = time.time()
r = grade_recipe(mod, bank, d, rec)
json.dump(r, open(sys.argv[1].replace(".json", "_grade.json"), "w"), indent=1)
p = r["primary"]; print("primary", p.get("nrmse"), p.get("late_nrmse"), p.get("success"), p.get("error"))
for i, f in enumerate(r["fresh"]): print(f"fresh{i}", f.get("nrmse"), f.get("late_nrmse"), f.get("success"), f.get("error"))
w = r["wrong_source"]; print("wrong", w.get("nrmse"), w.get("success"), w.get("error"))
print("passed", r["passed"], "fresh pass", r["fresh_passed_of_feasible"], "/", r["reference_feasible_fresh"], "time", round(time.time() - t0))
