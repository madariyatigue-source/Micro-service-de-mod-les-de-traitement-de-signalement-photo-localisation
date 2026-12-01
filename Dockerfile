FROM python:3.11-slim
WORKDIR /srv
ARG INSTALL_ML=false
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt && \
    if [ "$INSTALL_ML" = "true" ]; then \
      pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu; fi
COPY app app
COPY static static
COPY models models
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
# Image légère (mode mock) :   docker build -t oro-validation .
# Image avec le modèle ML :    docker build --build-arg INSTALL_ML=true -t oro-validation-ml .
# Lancement :                  docker run --env-file .env -p 8000:8000 oro-validation-ml
