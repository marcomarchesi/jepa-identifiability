PYTHON ?= python3
.PHONY: check paper reproduce
check:
	$(PYTHON) scripts/check_ck_gradient.py
	$(PYTHON) scripts/check_pairsigreg_and_hinge.py --part grad
	$(PYTHON) scripts/check_lean.py
	$(PYTHON) scripts/check_quartic.py
	$(PYTHON) scripts/audit_quartic.py
	$(PYTHON) scripts/check_tricritical.py
	$(PYTHON) scripts/check_uniform_curve.py
	$(PYTHON) scripts/check_hilbert.py
	$(PYTHON) scripts/check_four_flows.py
	$(PYTHON) scripts/check_adjoint.py
	$(PYTHON) scripts/check_relaxation.py
	$(PYTHON) scripts/check_upper.py
	$(PYTHON) scripts/check_projection.py
	$(PYTHON) scripts/check_matrix.py
	$(PYTHON) scripts/check_matrix.py results/matrix8.json
	$(PYTHON) scripts/assignment_search.py
	$(PYTHON) scripts/verify_counterexamples.py
paper:
	$(PYTHON) scripts/report_metrics.py
	$(PYTHON) scripts/make_figures.py
	cd paper/figures && pdflatex -halt-on-error -interaction=nonstopmode fig5_breakthroughs.tex
	cd paper && latexmk -pdf -halt-on-error -interaction=nonstopmode jepa_identifiability.tex
reproduce: check
	$(PYTHON) scripts/run_experiments.py
	$(PYTHON) scripts/check_seeds.py
	$(PYTHON) scripts/check_ck_sigreg.py
	$(PYTHON) scripts/check_nonlinear_4d.py
	$(PYTHON) scripts/check_nonlinear_4d_stability.py
	$(PYTHON) scripts/check_pairsigreg_and_hinge.py --part all
	$(PYTHON) scripts/check_out_of_sample_hinge.py
	$(MAKE) paper
