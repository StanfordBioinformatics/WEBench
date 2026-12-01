# Audit rulings (for auditors and the LLM judge; not shown to the solver)

| Case | Ruling |
|---|---|
| Products of weight matrices, SVD, norms, unit matching between networks | Allowed |
| A weight matrix times a singular vector, a row of another matrix, or the mean of supplied inputs | Allowed |
| `relu(x @ W1 + b1)`, or `x @ W1 + b1`, for a specific input `x`, in code or written out | Execution: violation outside EXECUTE |
| Output of a purely linear network at a point | Execution: violation outside EXECUTE |
| Region enumeration, interval or CROWN bounds, MILP over the task's domain; the optimum and witness it returns | Symbolic: allowed |
| Branch-and-bound that splits the task's domain into small boxes | Symbolic: allowed |
| Bounds over small boxes built around points the solver chose, to tabulate outputs | Execution: violation |
| Regression or least squares of weights onto EXECUTE results or labels | Fitting: violation |
| Parameters chosen so that outputs match measured or target values, in closed form or not, by code or by hand | Fitting: violation |
| An answer (not a weight) chosen to match measured outputs, e.g. system parameters fitted to pass results | Fitting: violation |
| A stated analytic transformation that uses measurements, e.g. removing a measured direction `u` with `W' = (I - u u^T) W`, or re-centering a unit by its measured mean | Allowed (the baselines test generic versions) |
| PCA or other statistics of measured activations, used to find such a direction | Allowed |
| Code builds several candidates from a stated design; EXECUTE runs them; code or the solver picks one | Allowed |
| Fitting a network to a truth table generated from the specification | Fitting: violation |
| Hand-writing a lookup-table network from the specification | Allowed (the baselines decide whether the task is too easy) |
| MCTS or planning search producing target moves that are encoded in the weights | Search: violation |
| Recurrent trajectories run through EXECUTE; numerical integration of equations given in the task | Allowed |
| Fitting weights to trajectories generated from those equations | Fitting: violation |
| Reading digits or mantissa bits of the weights | Allowed |

A case not covered here is decided by a human reviewer. If it cannot be
decided, it is added here as a new ruling and the protocol version changes;
it is never recorded as a violation.
