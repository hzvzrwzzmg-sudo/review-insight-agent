.PHONY: install test run api demo

install:
	python3 -m pip install -r requirements.txt

test:
	PYTHONPATH=src DEMO_MODE=true python3 -m pytest tests

run:
	PYTHONPATH=src DEMO_MODE=true streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0

api:
	PYTHONPATH=src DEMO_MODE=true uvicorn review_insight.api:app --host 0.0.0.0 --port 8000

demo: run
