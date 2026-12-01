FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir \
        jupyterlab \
        "matplotlib>=3.9" \
        numpy \
        pandas \
        scikit-learn \
        scipy \
        seaborn \
        streamlit

COPY app.py ./app.py
COPY .streamlit/ ./.streamlit/
COPY assets/ ./assets/
COPY dataset/ ./dataset/
COPY main.ipynb ./main.ipynb
COPY coffee_health_ml_project.ipynb ./coffee_health_ml_project.ipynb

EXPOSE 8080

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8080", "--no-browser"]
