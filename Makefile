.PHONY: test plots

test:
	python -m unittest discover -s tests -v

plots:
	bash generate_plots.sh
