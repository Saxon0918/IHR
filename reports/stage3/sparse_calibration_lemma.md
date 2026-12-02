# Sparse calibration and false-triangle tightness

Date: 2026-12-02. This report completes a restricted proof route suggested in
section 5.2 of the stage-3 protocol. It is a mathematical report only: no
research samples, simulations, fits, tests, or new empirical results were
produced for it. Frozen source, tests, configurations, preregistration, and
historical evidence are unchanged. No originality claim is made.

## Assumptions and notation

Let n tend to infinity. The following quantities and distributions are fixed
as n varies:

- a finite target latent-dyad average degree a>=0;
- a triple intensity b>=0;
- iid strictly positive weights W_i with E W_i=1 and
  m2=E W_i^2<infinity.

Write phi(x)=x/(1+x), x>=0. Given the weights and an intensity A>=0, dyads are
independent Bernoulli variables with probabilities

\[
\rho_{ij}(A,W)=\phi\!\left(\frac{A W_iW_j}{n-1}\right).
\tag{L1}
\]

Triple indicators are independent Bernoulli with

\[
\pi_n=\frac{b}{K_n},\qquad K_n=\binom{n-1}{2},
\]

independent of the weights and all dyad randomization. Take n sufficiently
large that n>=3, a<n-1 when a>0, and pi_n<=1. Observations are the noiseless OR
projection of simple dyads and triples.

For the Logistic-normal specialization, U_i are iid N(0,tau^2), with fixed
finite tau, and W_i=exp(U_i-tau^2/2). Thus m2=exp(tau^2). The conditional logit
in (L1) is alpha+U_i+U_j when

\[
\alpha=\log\frac{A}{n-1}-\tau^2.
\tag{L2}
\]

The intensity A is an **odds scale**, rather than the finite unconditional or
conditional expected degree. We use H_n for a population degree function,
Hhat_n for a sample-conditional degree function, and F_n for the number of
false triangles; these objects must not be confused.

## Lemma 1: fixed population-degree calibration (GEN-IID)

Define

\[
H_n(A)=(n-1)\,E\,\phi\!\left(\frac{A W_1W_2}{n-1}\right).
\]

For 0<a<n-1 there is a unique finite A_n^I>0 with H_n(A_n^I)=a. Furthermore,

\[
0\le A-H_n(A)\le \frac{A^2m_2^2}{n-1},\qquad A\ge0,
\tag{L3}
\]

and consequently

\[
A_n^I\longrightarrow a.
\tag{L4}
\]

In fact, for a>0 and all sufficiently large n,

\[
0\le A_n^I-a\le\frac{4a^2m_2^2}{n-1}.
\tag{L5}
\]

For a=0, the unique nonnegative solution is A_n^I=0; the corresponding
background endpoint is alpha=-infinity.

**Proof.** Strict positivity of W implies H_n is continuous and strictly
increasing, with H_n(0)=0 and H_n(A) tending to n-1 as A tends to infinity.
Existence and uniqueness follow by the intermediate value theorem.

For x>=0,

\[
0\le x-\phi(x)=\frac{x^2}{1+x}\le x^2.
\]

Substitute x=A W_1W_2/(n-1), use independence and E W=1, and multiply by n-1.
This proves (L3), including its coefficient and power of n-1.

Since H_n(A)<=A, its calibrated root satisfies A_n^I>=a. For every fixed
epsilon>0, (L3) gives H_n(a+epsilon)>a for all sufficiently large n, so
A_n^I<a+epsilon. This proves (L4) without assuming the root is bounded in
advance. In particular A_n^I<=2a eventually; applying (L3) at this now bounded
root gives (L5). A sufficient condition for that bracket is
n-1>4a*m2^2. The zero case follows directly from positivity of W. QED.

For the GEN-IID Gaussian generator whose finite unconditional expected dyad
degree is exactly a, this is precisely

\[
A_n^I=(n-1)\exp(\alpha_n+\tau^2).
\]

The statement is about the exact population calibration. A finite numerical
quadrature/root calculation has its separately recorded approximation error;
the lemma does not certify that numerical error automatically.

## Lemma 2: conditional-degree calibration (GEN-CAL)

For a realized weight vector define

\[
\widehat H_n(A)
=\frac2n\sum_{i<j}\phi\!\left(\frac{A W_iW_j}{n-1}\right),
\quad
S_{r,n}=\sum_{i=1}^n W_i^r.
\]

For 0<a<n-1 its unique positive root A_n^C, defined by
Hhat_n(A_n^C)=a, satisfies

\[
A_n^C\xrightarrow{P}a.
\tag{L6}
\]

The fixed-A comparison needed for this result is

\[
0\le
A\frac{S_{1,n}^2-S_{2,n}}{n(n-1)}-\widehat H_n(A)
\le
\frac{A^2(S_{2,n}^2-S_{4,n})}{n(n-1)^2}
\le\frac{A^2S_{2,n}^2}{n(n-1)^2}.
\tag{L7}
\]

**Proof.** For every positive finite weight vector, the same continuity,
strict monotonicity, and endpoint limits used in Lemma 1 hold for Hhat_n.
The linearized sum is exactly

\[
\frac2n\sum_{i<j}\frac{A W_iW_j}{n-1}
=A\frac{S_{1,n}^2-S_{2,n}}{n(n-1)}.
\]

The bound x-phi(x)<=x^2 gives the first upper bound in (L7), since
2*sum_{i<j} W_i^2 W_j^2=S2_n^2-S4_n. Dropping the nonnegative S4_n gives
the last upper bound. This step requires no finite fourth moment: S4_n is a
finite sample sum, and only an inequality involving S2_n is used subsequently.

The iid LLN and finite m2 imply S1_n/n tends to 1 and S2_n/n tends to m2 in
probability. Therefore, for every fixed A,

\[
\frac{S_{1,n}^2-S_{2,n}}{n(n-1)}\xrightarrow{P}1,
\qquad
\frac{A^2S_{2,n}^2}{n(n-1)^2}=O_P(n^{-1}),
\]

and Hhat_n(A) tends to A in probability. Given 0<epsilon<a, apply this result
at the two fixed values a-epsilon and a+epsilon. With probability tending to
one their degree functions lie on opposite sides of a. Monotonicity then
places A_n^C between those values, proving (L6). The case a=0 has root zero
exactly. With a common nested iid sequence the strong LLN also yields an
almost-sure version, but the in-probability assertion suffices here. QED.

To connect this to the historical centered-effect generator, let
u_i=U_i-Ubar_n and let alpha_cal,n be chosen **before dyad/triple sampling**
to make the conditional expected dyad degree a. Then

\[
\alpha_{eff,n}=\alpha_{cal,n}-2\overline U_n,
\qquad
A_n^C=(n-1)\exp(\alpha_{eff,n}+\tau^2).
\tag{L8}
\]

This follows from the exact equality

\[
\alpha_{cal,n}+u_i+u_j
=\log\frac{A_n^C}{n-1}-\tau^2+U_i+U_j.
\]

Thus centering does not require treating the centered effects as independent;
the proof uses the original uncentered iid weights. In particular
n*exp(alpha_eff,n) tends in probability to a*exp(-tau^2). No independence
between the random calibrated root A_n^C and the weights is asserted.

## Lemma 3: a conditional false-triangle bound

Let A_n be any nonnegative measurable function of the weights satisfying
A_n=O_P(1). Given W, generate independent dyads by (L1) using this A_n, and
independent triples with the fixed b intensity above. In particular this
includes both calibrated roots from Lemmas 1 and 2. Let

\[
F_n=\sum_{i<j<k}
\mathbf1\{Z_{ijk}=0,\ G_{ij}=G_{ik}=G_{jk}=1\}.
\]

Write c=2b. Then the following bound holds pointwise in the weights:

\[
E[F_n\mid W]\le B_n(W),
\]

\[
B_n(W)=\frac1{(n-1)^3}\left[
\frac{A_n^3}{6}S_{2,n}^3
+\frac{A_n^2c}{2}S_{2,n}S_{1,n}^2
+\frac{A_nc^2(n-2)}2 S_{1,n}^2
+c^3\binom n3\right].
\tag{L9}
\]

Consequently

\[
E[F_n\mid W]=O_P(1),\qquad F_n=O_P(1).
\tag{L10}
\]

**Proof.** Conditional on W and Z_ijk=0, the remaining latent generators of
the three internal pairs are disjoint. Their probabilities are

\[
R_{ij}=1-(1-\rho_{ij})(1-\pi_n)^{n-3}
\le\rho_{ij}+(n-3)\pi_n
\le\frac{A_nW_iW_j+2b}{n-1}.
\]

Therefore the exact conditional expectation is

\[
E[F_n\mid W]=(1-\pi_n)\sum_{i<j<k}R_{ij}R_{ik}R_{jk}
\le\frac1{(n-1)^3}\sum_{i<j<k}
(A_nW_iW_j+c)(A_nW_iW_k+c)(A_nW_jW_k+c).
\tag{L11}
\]

Dropping 1-pi_n only weakens the upper bound. Expand the final product. The
four powers of A_n have the following nonnegative coefficient sums:

\[
\begin{aligned}
\sum_{i<j<k}W_i^2W_j^2W_k^2
&\le S_{2,n}^3/6,\\
\sum_{i<j<k}(W_i^2W_jW_k+W_j^2W_iW_k+W_k^2W_iW_j)
&=\sum_i W_i^2\sum_{\substack{j<k\\j,k\ne i}}W_jW_k
\le S_{2,n}S_{1,n}^2/2,\\
\sum_{i<j<k}(W_iW_j+W_iW_k+W_jW_k)
&=(n-2)\sum_{i<j}W_iW_j
\le(n-2)S_{1,n}^2/2,\\
\sum_{i<j<k}1&=\binom n3.
\end{aligned}
\]

These are exactly the coefficients in (L9); there is no missing factor of
three in its second or third terms. The factors of three reappear when the
distinct-index sums are averaged, as below.

Since S1_n/n=O_P(1), S2_n/n=O_P(1), A_n=O_P(1), and b is fixed, each term in
B_n is O_P(1). For example the first two numerators have order n^3, as does
(n-2)*S1_n^2 in the third; their common denominator has order n^3. This proves
the first assertion of (L10).

For the second, conditional Markov gives, for every L,K>0,

\[
P(F_n>K)
\le P(B_n>L)+\frac LK.
\tag{L12}
\]

Tightness of B_n followed by a sufficiently large K proves tightness of F_n.
No independence among the false-triangle indicators is needed. QED.

### Which unconditional expectation claim follows?

For deterministic bounded A_n, including GEN-IID calibration, average the
**distinct-index expansion in (L11)**. Independence gives

\[
E F_n\le\frac{\binom n3}{(n-1)^3}
\left[A_n^3m_2^3+3A_n^2c\,m_2+3A_nc^2+c^3\right]=O(1).
\tag{L13}
\]

Only second moments of an individual weight are needed. One must not instead
take expectations of the looser S2_n^3 term in (L9) and silently assume a sixth
moment; repeated-index terms were introduced solely for a probability-order
bound.

For GEN-CAL, A_n^C depends on the same weights. It cannot be pulled out of
expectations in that calculation. Lemmas 2 and 3 establish the in-probability
statements (L10), **not a uniform bound E F_n=O(1)**. Such an unconditional
claim would need an additional uniform-integrability/tail argument, which is
not supplied here. Every finite-n expectation exists since F_n<=binom(n,3),
but that fact is not a uniform bound in n.

## Corollary: the triangle intensity rate

Let N_n be the number of true triples and T_n the observed triangle count.
For the exact noiseless simple projection,

\[
T_n=N_n+F_n,
\quad N_n\sim\operatorname{Bin}\left(\binom n3,\pi_n\right),
\quad E N_n=nb/3,
\quad\operatorname{Var}(N_n)\le nb/3.
\]

Under either calibrated generator above, for fixed b>0,

\[
\widehat b_n-b
=\frac{3}{n}\left(N_n-\frac{nb}{3}\right)+\frac{3F_n}{n}
=O_P(n^{-1/2})+O_P(n^{-1})
=O_P(n^{-1/2}),
\qquad \widehat b_n=3T_n/n.
\tag{L14}
\]

The first rate follows directly from the binomial variance bound; the second
from Lemma 3. Dependence between N_n and F_n does not invalidate their sum.
When b=0, N_n=0 exactly and

\[
\widehat b_n=3F_n/n=O_P(n^{-1}).
\tag{L15}
\]

Relative error at b=0 is undefined. These rates do not imply the absence of
false triangles in finite graphs, vanishing graphwise false-positive
probability, or exact recovery of the latent hypergraph. For GEN-CAL they do
not imply a convergence rate for the unconditional mean bias without the
additional expectation control just discussed.

## Limits of the result

- Calibration uses only latent weights **before** sampling D and Z. A fitted
  A(G) depending on the observed graph does not meet the conditional
  independent-generation assumption of Lemma 3.
- Fixed finite weight moments and fixed a,b are essential. Increasing tau,
  increasing intensity, triangle closure, dependent dyads, node-dependent
  triple propensities, repeated events, or noisy projection require a new
  argument.
- O_P(1) can have a very large finite-n scale. Neither (L13) nor its CAL
  counterpart establishes that false triangles are negligible at n=100.
- This report proves no empirical f2 LLN/CLT, finite-n global moment
  identifiability, parameter-estimation confidence coverage, or improvement
  in candidate background prediction, AP, F1, or calibration.
- Exact algebra and conditional asymptotics are not evidence of originality.
  The protocol's required comparison with existing subgraph-generation and
  sparse-network theory remains outstanding.
