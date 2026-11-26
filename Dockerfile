FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir \
        jupyterlab \
        matplotlib \
        numpy \
        pandas \
        scikit-learn \
        scipy \
        streamlit

COPY app.py ./app.py
COPY dataset/ ./dataset/
COPY main.ipynb ./main.ipynb

EXPOSE 8080

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8080", "--no-browser"]
