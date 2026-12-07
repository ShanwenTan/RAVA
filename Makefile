test:
	python -m pytest -q

quality:
	ruff check rava scripts tests
	ruff format --check rava scripts tests
