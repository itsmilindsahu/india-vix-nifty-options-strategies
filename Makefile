PYTHON ?= python

.PHONY: run test app new-filters

run:
	$(PYTHON) -m vrp.pipeline

test:
	$(PYTHON) -m pytest tests -v --tb=short

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py

new-filters:
	$(PYTHON) -m vrp.experiments.new_filters --bootstrap-reps 1000
