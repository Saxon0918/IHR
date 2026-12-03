# S2 mathematical audit before study

The supplied equations for exact mean elimination, bounded missing-neighborhood moments, two-A inequalities, uniform inversion, eliminated Jacobian/determinant, true weighted-mass peak, Gaussian heat derivative, fixed-weight optimality, covariance-mismatch bounds and exact error decomposition are valid under their stated finite GEN-IID model and full-rank/SPD conditions. Independent numerical references test these claims separately; finite tests are not proofs of global identifiability.

For v=0 with p=sigma(alpha), mu_v=(1-2p)mu_alpha and A_m,v=A_m[-m p(1-2p)+choose(m,2)p²]. At fixed mean, tilde A_v=choose(m,2)p² A_m and tilde A_b=choose(m,2)A_m/(Kq). Thus m=0 is constant and m=1 duplicates the mean: small-n prescribed percentages cannot certify three-parameter inversion. Heat derivatives must include random effects of all shared nodes.

Exact mean/absence bounds characterize necessary population-matching conditions. They do not give strict probability bounds for true b from one sample and do not constrain the unrestricted EXT5 minimum-distance domain. The total C10 response is not identical to the real-hyperedge mass contribution; a peak of the latter is not by itself a global nonidentification proof. Finite profile searches may miss branches and always retain global_certified=False.

The covariance optimality/mismatch statements are fixed-J local linear claims. The target-driven pilot remains dependent on observed-moment noise even with independent calibration. The matrix quadratic boundary projection updates nuisance coordinates too; clipping only b is generally different. General non-diagonal preconditioning needs a metric projection, so reported Euclidean KKT maps use positive diagonal parameter steps only.

For a fixed point theta and independently fixed statistic/weight, exchangeable reference graphs give a conservative pointwise Monte Carlo p value. Repeating an adaptive pilot on reference graphs does not restore exchangeability when the observation first selects a different generating theta. No plug-in finite-sample confidence or detection guarantee is implemented or claimed.

Common new solvers use the same finite public domain. Original RE3 may additionally compare the zero-background closure and is separately labeled; its implementation/results are preserved. Unknown node effects are not supplied by known population parameters. Accurate b does not establish any candidate hyperedge posterior or structure recovery.
