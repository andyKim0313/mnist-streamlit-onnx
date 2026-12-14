# MNIST 손글씨 숫자 인식 웹 서비스 (Streamlit + ONNX Runtime)

GitHub ONNX Model Zoo에서 제공하는 공식 `mnist-12.onnx` 모델과 Streamlit을 결합하여, 사용자가 웹 캔버스에 직접 그린 손글씨 숫자(0~9)를 실시간으로 전처리·추론하고 결과를 저장하는 AI 웹 서비스입니다.

## 주요 기능 및 화면 구성

1. **입력 캔버스 (`streamlit-drawable-canvas`)**
   - 마우스로 0~9 숫자를 그릴 수 있는 280×280 캔버스 및 펜 굵기 조절 기능 제공
2. **전처리 이미지 표시**
   - `RGBA → 흑백 → 바운딩 박스 크롭 → 비율 유지 20×20 리사이즈 → 28×28 질량 중심 정렬 → [0, 1] 정규화` 결과를 시각적으로 표시
3. **모델 추론 결과**
   - ONNX Runtime CPU 세션으로 추론한 0~9 클래스별 Softmax 확률을 Altair 막대 차트로 시각화
4. **이미지 저장소**
   - 사용자가 그린 이미지와 예측 레이블, 신뢰도(%), 저장 시각을 카드 형태로 저장·관리 (`saved_images/` 영속화)
5. **모델 관리 및 캐싱**
   - `mnist-12.onnx` 모델 자동 다운로드, Git LFS 포인터 검증, `@st.cache_resource` 기반 세션 간 메모리 캐싱

## 로컬 실행 방법

```bash
# 1. 가상환경 생성 및 의존성 설치
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# 2. Streamlit 앱 실행
.venv/Scripts/streamlit.exe run app.py
```

## Docker 빌드 및 Docker Hub 배포

```bash
# 1. 도커 이미지 빌드
docker build -t <DOCKERHUB_USERNAME>/mnist-streamlit-onnx:latest .

# 2. 로컬 컨테이너 테스트 (http://localhost:8501)
docker run -d --name mnist-app -p 8501:8501 <DOCKERHUB_USERNAME>/mnist-streamlit-onnx:latest

# 3. Docker Hub 로그인 및 푸시
docker login
docker push <DOCKERHUB_USERNAME>/mnist-streamlit-onnx:latest
```
