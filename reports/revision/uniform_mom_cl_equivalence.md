# Uniform MOM-triangle and full triad composite-likelihood equivalence

Date: 2026-12-02. This is a pre-study mathematical audit prompted by a technical
integration observation. It uses no research-matrix results and changes no
source, tests, configuration, hyperparameters, or frozen study choices. The
derivation is not a claim of originality or a literature novelty assessment.

## Statement and scope

For one fixed observed graph on n >= 3 vertices, consider the protocol's
independent dyad/triple, exact OR-projection model with a shared dyad probability
rho and shared triple probability pi. Include **every** three-vertex subset in
the triad composite likelihood, with its complete observed three-edge pattern.

If the MOM-triangle solution is strictly inside the allowed parameter domain,
then it is the **unique global maximizer** of the uniform, unpenalized full triad
composite likelihood. This is stronger than equality of local stationary
points. Positive rescaling of that objective does not change the conclusion.
It therefore applies to the uniform PE07 objective L_T/(n-2), where the
node-effect ridge term is identically zero.

The interior qualification includes a positive latent background, an interior
triple prior, an inactive kappa3 cap, and any inactive finite logit bounds. A
clipped moment solution at an upper boundary generally need not be the
constrained composite-likelihood maximizer. The pi=0 lower boundary has a
useful additional equivalence described below.

"Sufficient statistics" below refers to an algebraic representation of the
**composite objective** using a normalized single-triad family. It does not
assert that these are sufficient statistics for the complete graph likelihood,
or that different triads are independent observations.

## Two-dimensional exponential-family representation

For a labelled triad e, let x be its three observed edge indicators, K(x) their
sum, and I(x)=1{x=111}. Write

\[
r=1-(1-\rho)(1-\pi)^{n-3}.
\]

The exact triad distribution is

\[
p_{\rho,\pi}(x)=
\begin{cases}
(1-\pi)r^{K(x)}(1-r)^{3-K(x)},& x\ne111,\\
\pi+(1-\pi)r^3,&x=111.
\end{cases}
\]

For 0<r<1 and 0<=pi<1, define

\[
\alpha=\log\frac r{1-r},\qquad
\beta=\log\left(1+\frac{\pi}{(1-\pi)r^3}\right).
\]

Then each of the eight labelled patterns has probability

\[
p_{\alpha,\beta}(x)
=\exp\{\alpha K(x)+\beta I(x)-A(\alpha,\beta)\},
\]

with normalizer

\[
A(\alpha,\beta)
=\log\left[(1+e^\alpha)^3+(e^\beta-1)e^{3\alpha}\right]
=-\log(1-\pi)-3\log(1-r).
\]

The inverse transformation is

\[
r=\operatorname{sigmoid}(\alpha),\quad
\pi=\frac{(e^\beta-1)r^3}{1+(e^\beta-1)r^3},\quad
\rho=1-\frac{1-r}{(1-\pi)^{n-3}}.
\]

The mathematical exponential family is well defined for all finite alpha,beta.
The generative model occupies the subset beta>=0 together with rho>=0, and
whatever additional predeclared bounds are imposed. In the generative
interior, the change of coordinates from (rho,pi) to (alpha,beta) is nonsingular:
dr/drho=(1-pi)^(n-3)>0, d alpha/dr>0, and d beta/d pi at fixed r is positive.

## The observed composite statistics and score equations

Let M be the graph's number of edges, T its number of triangles, and
C=binom(n,3). For the full collection of observed triads,

\[
\sum_e K(x_e)=(n-2)M,
\qquad \sum_e I(x_e)=T.
\]

Consequently the **exact** uniform triad composite objective is

\[
L_T=(n-2)M\alpha+T\beta-C A(\alpha,\beta)
=C\{3\widehat m\alpha+\widehat t\beta-A(\alpha,\beta)\},
\]

where m_hat=M/binom(n,2) and t_hat=T/C. The identities

\[
\partial_\alpha A=E[K]=3m,\qquad
\partial_\beta A=E[I]=t
\]

give the score equations

\[
m=\widehat m,\qquad t=\widehat t.
\]

For this model,

\[
m=\pi+(1-\pi)r,
\qquad
t=\pi+(1-\pi)r^3.
\]

Eliminating r gives exactly the B3 equation

\[
\widehat t
=\pi+\frac{(\widehat m-\pi)^3}{(1-\pi)^2},
\qquad
\rho=1-\frac{1-\widehat m}{(1-\pi)^{n-2}}.
\]

Thus an interior composite-likelihood stationary point is precisely the
MOM-triangle solution, including the same latent rho, not merely the same pi.

## Why this is a global and unique result

For finite natural parameters, every labelled triad pattern has positive
probability. The Hessian of A is

\[
\nabla^2 A=\operatorname{Cov}_{\alpha,\beta}(K,I).
\]

It is positive definite: the possible sufficient-statistic values include
(0,0), (1,0), (2,0), and (3,1), and no nonzero linear combination of K and I is
constant on them. Therefore L_T is strictly concave in the two natural
parameters on the enlarged exponential family.

Any finite point satisfying the two score equations is consequently its
unique global maximum. If that point is in the generative and computational
feasible domain, it is also the unique global maximum over that domain, even
if that domain is not convex in natural coordinates. The invertible parameter
mapping transfers uniqueness back to (rho,pi).

This does **not** claim that L_T is concave in the original rho/pi or
logit-rho/kappa3 coordinates, nor that an arbitrary finite-budget optimizer
will find the maximum. A numerical discrepancy can still arise from active
constraints, floating-point tolerances, incomplete optimization, or an
implementation error. No optimization-certification flags in existing output
have been changed by this report.

## Feasibility and boundary qualifications

For 0<m_hat<1, the physical density-derived upper bound is

\[
\pi_{\rm dens}=1-(1-\widehat m)^{1/(n-2)}.
\]

The function

\[
f(\pi)=\pi+\frac{(\widehat m-\pi)^3}{(1-\pi)^2}
\]

is strictly increasing on [0,pi_dens], since

\[
f'(\pi)=(1-r)^2(1+2r)>0,
\qquad r=\frac{\widehat m-\pi}{1-\pi}.
\]

Without tighter bounds, a strictly physical interior moment solution exists
exactly when

\[
\widehat m^3<\widehat t<f(\pi_{\rm dens}).
\]

For an additional cap, replace the upper endpoint by the smaller allowed pi,
and check the recovered rho against any finite logit box. Empty and saturated
graphs do not satisfy the interior theorem; their analytical conventions and
identifiability flags remain important.

### The pi=0 boundary can still agree exactly

Suppose 0<m_hat<1 and t_hat<=m_hat^3, with rho=m_hat allowed by the numerical
domain. At pi=0, beta=0 and rho=r=m_hat. The natural-coordinate gradient there
is

\[
\nabla L_T=(0,C(\widehat t-\widehat m^3)).
\]

Every physical point has beta>=0. The supporting-hyperplane inequality for a
concave function therefore proves that no physical point can improve L_T.
Thus lower-clipped MOM-triangle and the unpenalized uniform CL maximum also
coincide in this case. An active boundary is a reason to check the theorem's
conditions, not an assertion that the estimators must differ.

### An upper-clipped moment solution generally is not the constrained CL MLE

Clipping pi while retaining the empirical m matches only one statistic.
Constrained CL can trade off errors in both statistics, so it need not retain
m=m_hat at its boundary optimum.

A concrete deterministic counterexample is the five-node observed graph
consisting of K4 plus an isolated vertex. It has M=6, T=4, m_hat=.6, t_hat=.4.
Density-bound legalization gives

\[
\pi_{\rm MOM}=1-.4^{1/3}=.2631937002719227,\qquad\rho_{\rm MOM}=0.
\]

At this point the model triangle probability is only .33357122002628525. Along
the feasible rho=0 boundary, the derivative of the raw L_T with respect to pi
is -2.366180862308966 at the moment solution. Reducing pi by .001 improves the
raw composite objective from -18.2514051402858 to -18.249146505327072. Therefore
the legalized MOM point is not even stationary along the feasible boundary.

These numbers are a direct evaluation of a fixed algebraic example, not a
generated network experiment or an optimization study.
The example lies on the physical model's closed rho=0 boundary. A finite-logit
implementation can only approach that point; the example establishes the
failure of general upper-clipping equivalence in the physical domain, rather
than claiming the finite-logit optimizer permits exact rho=0.

An independent kappa3 cap can produce the same distinction. At a capped MOM
point that matches m but has t_hat>t_model, with positive rho, changing rho at
fixed pi changes beta as well as alpha. In fact

\[
\left.\frac{\partial\beta}{\partial r}\right|_\pi
=-\frac{3h}{r(1+h)}<0,
\qquad h=\frac\pi{(1-\pi)r^3}.
\]

The remaining triangle-score residual makes the CL derivative nonzero in
general. The frozen study deliberately uses MOM's own density boundary and a
separate CL kappa3 cap; this report does not harmonize or alter those choices.

## Extension to the frozen weighted uniform objective

For any fixed omega in (0,1], consider

\[
J_\omega=(1-\omega)L_E+\omega L_T/(n-2)
\]

with no nonconstant penalty. A feasible interior MOM-triangle solution
maximizes L_T globally and also maximizes the edge composite likelihood L_E,
because it matches m_hat. It therefore maximizes every such nonnegative
weighted combination; strictness of the positive triad term makes the joint
parameter solution unique. At omega=0 only the marginal density is matched
and rho/pi are not separately identified.

This extension does not apply unchanged to fixed-known-pi fits, node-specific
background probabilities, nonconstant priors or penalties, selected/sampled
triad objectives, or active parameter restrictions.

## Interpretation for the revision study

- Equality between interior uniform PE05 and PE07 is predicted by the model
  and the two objective functions. It is not evidence of a data leak, nor an
  independent empirical confirmation of two distinct estimation principles.
- Uniform PE07 should not be presented as a statistically new interior
  improvement over MOM-triangle. Its boundary behavior and numerical checks
  can differ; the heterogeneous extension is a separate statistical problem.
- The result is a finite-graph optimization identity. It adds no consistency,
  efficiency, calibration, full-evidence, reconstruction, or robustness claim.
- Overlapping triads remain dependent. Their count is not an independent
  sample size, and ordinary independent-factor Hessian standard errors do not
  follow from this exponential-family algebra.
- The planned comparisons can remain as frozen implementation/strong-baseline
  checks. No results-based retuning, new Gate claim, or study-scope change is
  justified by this report alone.
