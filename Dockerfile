# Python 3.11 슬림 이미지를 기반으로 MNIST Streamlit ONNX 서비스 컨테이너 구성
FROM python:3.11-slim

# 파이썬 버퍼링 해제 및 .pyc 생성 방지
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 헬스체크 및 기본 런타임용 최소 패키지 설치
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 의존성 먼저 설치하여 도커 레이어 캐시 최적화
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 애플리케이션 소스 코드 및 Streamlit 설정 복사
COPY .streamlit/ ./.streamlit/
COPY model_utils.py app.py ./

# 이미지 빌드 시점에 MNIST ONNX 모델을 사전 캐싱 (런타임 시작 속도 개선)
RUN python -c "from model_utils import download_model; download_model()"

# Streamlit 기본 포트 노출
EXPOSE 8501

# 컨테이너 상태 점검용 헬스체크
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Streamlit 웹 서비스 실행
ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
