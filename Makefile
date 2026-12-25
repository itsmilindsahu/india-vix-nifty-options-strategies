PYTHON ?= python

.PHONY: run test app download-bhavcopy real-comparison

run:
	$(PYTHON) -m vrp.pipeline

test:
	$(PYTHON) -m pytest tests -v --tb=short

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py

download-bhavcopy:
	@echo "Set BHAV_START and BHAV_END (YYYY-MM-DD); archives are cached under data/raw/bhavcopy/"
	$(PYTHON) -c "from vrp.data.download import download_bhavcopy_range; import os; download_bhavcopy_range(os.environ['BHAV_START'], os.environ['BHAV_END'], 'data/raw')"

real-comparison:
	$(PYTHON) -c "import sys; sys.path.insert(0, 'src'); from vrp.experiments.real_vs_model import main; main()"
