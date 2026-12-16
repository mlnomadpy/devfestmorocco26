export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
.PHONY: prepare smoke run summary report test
prepare:
	python prepare.py
smoke:
	python benchmark.py --steps 2 --seeds 11 --out data/smoke
run:
	python benchmark.py
summary:
	python summarize.py
	python followup_summary.py
	python -m v2.summarize
	python -m scale.analyze
	python -m scale.frozen
	python -m matrix.paper
report: summary
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
test:
	python -m unittest discover -s tests -v
