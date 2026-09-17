FROM public.ecr.aws/deep-learning-containers/pytorch-training:2.8.0-gpu-py312-cu129-ubuntu22.04-sagemaker-v1.32 AS training

ENV PYTHONUNBUFFERED=TRUE
ENV PYTHONDONTWRITEBYTECODE=TRUE

ENV SAGEMAKER_SUBMIT_DIRECTORY="/opt/ml/code"
ENV SAGEMAKER_PROGRAM="train.py"

ENV PATH="/opt/ml/code:${PATH}"

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/ml/code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY train.py .
COPY data.yaml .

RUN chmod +x train.py
RUN chmod +rx data.yaml