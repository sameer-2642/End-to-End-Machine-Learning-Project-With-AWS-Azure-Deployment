FROM python:3.13-slim-bookworm

COPY . /app

WORKDIR /app

RUN pip install -r requirements.txt

CMD ["python", "application.py"]
