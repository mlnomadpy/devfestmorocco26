export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
.PHONY: prepare smoke run summary report test clean
prepare:
	$(PYTHON) prepare.py
smoke:
	$(PYTHON) benchmark.py --steps 2 --seeds 11 --out data/smoke
run:
	$(PYTHON) benchmark.py
summary:
	$(PYTHON) summarize.py
	$(PYTHON) followup_summary.py
	$(PYTHON) -m v2.summarize
	$(PYTHON) -m scale.analyze
	$(PYTHON) -m scale.frozen
	$(PYTHON) -m matrix.analyze --check
	$(PYTHON) -m matrix.paper
	$(PYTHON) -m field.analyze
	$(PYTHON) -m field.plot
report: summary
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex legacy.tex
test:
	$(PYTHON) -m unittest discover -s tests -v
clean:
	cd report && latexmk -c report.tex legacy.tex && rm -f *.bbl *.synctex.gz

.PHONY: quality
quality:
	$(PYTHON) -m matrix.quality --summarize
	$(PYTHON) -m matrix.screen --summarize
	$(PYTHON) -m matrix.operating
	$(PYTHON) -m field.paired_report
	$(PYTHON) -m field.brightness --summarize
	$(PYTHON) -m matrix.quality_plot

.PHONY: vit-report
vit-report:
	$(PYTHON) -m field.grid_report
	$(PYTHON) -m field.grid_plot

.PHONY: patch-report
patch-report:
	$(PYTHON) -m field.patch_report
	$(PYTHON) -m field.patch_plot

.PHONY: surface-report
surface-report:
	$(PYTHON) -m field.surface_report
	$(PYTHON) -m field.transfer summarize
	$(PYTHON) -m field.surface_plot
