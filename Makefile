.PHONY: data eda train temporal targeting install test lint all clean serve docker gate repro mlflow-ui monitor

install:
	pip install -e ".[dev,mlops]"

data:
	python -m bankmkt.data

eda:
	python -m bankmkt.eda

train:
	python -m bankmkt.train

temporal:
	python -m bankmkt.temporal

targeting:
	python -m bankmkt.targeting

all: data eda train temporal targeting

serve:
	uvicorn bankmkt.api:app --reload --port 8000

docker:
	docker build -t bank-marketing-targeting .
	docker run --rm -p 8000:8000 bank-marketing-targeting

gate:
	python -m bankmkt.quality_gate

repro:
	dvc repro

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

monitor:
	python -m bankmkt.monitoring

test:
	pytest -q

lint:
	ruff check src tests

clean:
	rm -rf data models logs mlruns mlflow.db reports/*.json reports/*.png reports/*.html .pytest_cache
