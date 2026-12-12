.PHONY: help install lint test coverage golden docker-build docker-test clean

help:  ## list the targets
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "%-14s %s\n", $$1, $$2}'

install:  ## install the package with the dev tools
	python -m pip install -e ".[dev]"

lint:  ## ruff
	ruff check .

test:  ## unit and integration tests
	pytest

coverage:  ## tests with a coverage report
	pytest --cov=roads --cov-report=term-missing

golden:  ## regenerate the golden vectoriser output from the original script
	python tools/generate_golden.py

docker-build:  ## build the runtime image
	docker build -t hotosm-roads .

docker-test:  ## build the image and run lint plus the test suite inside it
	docker build --target test -t hotosm-roads:test .

clean:  ## drop caches and run artefacts
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist *.egg-info runs
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
