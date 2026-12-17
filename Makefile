PYTHON ?= python

.PHONY: run test app

run:
	$(PYTHON) -m vrp.pipeline

test:
	$(PYTHON) -m pytest tests -v --tb=short

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py
