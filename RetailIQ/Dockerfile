# Optional. Not tested in the environment where this project was written.
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY retail_sales_app.py .
COPY .streamlit .streamlit
RUN mkdir -p data/raw artifacts/models artifacts/reports artifacts/processed
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "retail_sales_app.py", "--server.address=0.0.0.0"]
