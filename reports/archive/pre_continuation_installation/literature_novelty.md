# Literature and contribution ledger

Status date: 2026-12-02 (Asia/Shanghai). This is a targeted source comparison,
not an exhaustive novelty audit. The protocol's bibliography is not treated as
independent verification. Original downloaded documents and their hashes are
preserved in docs/source_manifest.json.

- R1: author implementation was verified in graph-tool documentation as
  `graph_tool.inference.CliqueState`. Compiled graph-tool is absent in the
  development interpreter; the adapter reports unavailable rather than a score.
- R6, R7 and R8: exact HTML versions linked by the protocol were downloaded.
  Metadata titles match. Targeted theorem/section comparisons are recorded in
  docs/literature_crosscheck.md when completed.
- R8 code: author repository commit aac49822bfbec010b793133d271633065606625e
  was retrieved unchanged. The adapter passes truth_bits=None, retains default
  search parameters and documents any output size cap. It uses an isolated
  scikit-learn 1.3.2 / clustering-mi 0.1.6 dependency directory.

Candidate C1 (finite-size coordinate risk / mixed-order exact limitation), C2
(heterogeneous false-candidate rate / error propagation), C3 (targeted inference
and calibrated failure analysis) remain candidate contributions. Bayes modelling,
SBM, degree correction, clique covers, EM, Gibbs, MILP and mixed edge sizes are
established tools and are not presented as original contributions.

No current result supports a claim of complete mixed-order optimal thresholds,
universal superiority, or first heterogeneous Bayesian hypergraph reconstruction.

Software workflow acknowledgement: Scientific Agent Skills informed bounded
resource checking and evidence-preserving figures. Retrieved arXiv metadata:
Timothy Kassis, Vinayak Agarwal, Yuhuan He, Darshil Patel, Aubrey M. Brueckner
(2026), Scientific Agent Skills: A Library of Procedural Knowledge for Research
Agents, arXiv:2609.00065, https://doi.org/10.48550/arXiv.2609.00065.
