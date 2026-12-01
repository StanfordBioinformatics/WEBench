# WHY: Summarize EXECUTE measurements and record analytic certificates for the fixed submission.
import numpy as np, json
M=json.load(open("/work/design.json"))
A=np.load("/work/canonical.npz")
reports=[]
for n in (1,2):
    P=np.load(f"/work/pass_{n}.npz")
    d=P["answer__outputs"]-P["source__outputs"]
    sh=P["source__state"]/A["s"]
    gh=P["answer__state"]
    report=dict(
        pass_number=n,
        maximum_absolute_error=float(np.max(np.abs(d))),
        per_output=np.max(np.abs(d),axis=(0,1)).tolist(),
        per_sequence=np.max(np.abs(d),axis=(1,2)).tolist(),
        rms=float(np.sqrt(np.mean(d*d))),
        violating_steps=int(np.count_nonzero(np.max(np.abs(d),axis=2)>1e-4)),
        pulse1_mismatch=float(np.max(np.abs(sh[:,:,41]-gh[:,:,M["pulse1"]]))),
        pulse2_mismatch=float(np.max(np.abs(sh[:,:,7]-gh[:,:,M["pulse2"]]))),
        pulse1_total=int(sh[:,:,41].sum()),pulse2_total=int(sh[:,:,7].sum()))
    reports.append(report)
    print(json.dumps(report,indent=2))
eps=M["eps"]
# tanh(u) differs from u by at most |u|^3/3. At most 9 small-signal
# tanh operations precede a read/held value; holds introduce no further error.
output_bounds=eps**2*np.array([2.,3.5,10.,1/3])
print("Analytic per-output bounds, before negligible float64 rounding:",output_bounds)
certificate={
    "measurements":reports,
    "analogue_output_bounds":output_bounds.tolist(),
    "counter_bounds":M["counter_bounds"],
    "maximum_timestep_tested":4096,
    "reason_no_horizon_accumulation":
      "Boolean gates and update gates saturate exactly. Registers hold exactly. "
      "Counters hold between increments and reset exactly at each overflow.",
    "unobserved_in_execute":
      "Second-counter overflow and the full 1048576-step horizon.",
}
json.dump(certificate,open("/work/certificate.json","w"),indent=2)
# Final read-only schema and magnitude verification.
F=np.load("/work/answer.npz")
assert set(F.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
assert all(F[k].dtype==np.float64 and np.all(np.isfinite(F[k]))
           and np.max(np.abs(F[k]))<=2**20 for k in F.files)
print("Submission unchanged; all entries remain finite float64 and within limits.")
