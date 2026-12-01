# WHY: Compare EXECUTE results without running networks or modifying weights.
import numpy as np

S = np.load("/work/pass_1.npz")
T = np.load("/work/pass_2.npz")
print("Saved keys:", S.files, T.files)
ys = S["source__outputs"]
yt = T["answer__outputs"]

errors = np.max(np.abs(yt[:,:513,:] - ys[:,::2,:]), axis=(1,2))
print("Maximum reclocking error through target step 512:", errors)
print("Exact equality:", [
    np.array_equal(yt[j,:513,:], ys[j,::2,:]) for j in range(len(ys))
])
for j in range(len(ys)):
    print("Test", j, "source third-output event indices:",
          np.flatnonzero(ys[j,:,2] != 2).tolist())
    print("Test", j, "target third-output event indices:",
          np.flatnonzero(yt[j,:,2] != 2).tolist())

delay_error = np.max(np.abs(yt[:,1:,0] - (2 + 3*(yt[:,:-1,2]-2))))
small_period_error = np.max(np.abs(yt[:,12:,3] - yt[:,:-12,3]))
print("Observed one-step delay identity error:", delay_error)
print("Observed period-12 output identity error:", small_period_error)
print("Observed second-output deviation from -2:", np.max(np.abs(yt[:,:,1]+2)))

assert np.all(errors == 0)
assert delay_error == 0 and small_period_error == 0
