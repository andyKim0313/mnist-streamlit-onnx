"""
MNIST ONNX 모델 관리, 이미지 전처리 및 추론 유틸리티 모듈.

주요 기능:
1. GitHub ONNX Model Zoo에서 MNIST ONNX 모델(mnist-12.onnx) 자동 다운로드
2. ONNX Runtime 추론 세션 로드
3. 캔버스 RGBA 이미지를 MNIST 입력 규격(1, 1, 28, 28)에 맞게 전처리
   - 흑백 변환 -> 바운딩 박스 크롭 -> 비율 유지 리사이즈(20x20)
   - 28x28 중앙 배치 -> 질량 중심(Center of Mass) 정렬 -> [0, 1] 정규화
4. ONNX 모델 추론 및 Softmax 기반 0~9 클래스별 확률 계산
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import onnxruntime as ort
import requests
from PIL import Image

# 모델 저장 경로 및 파일명 설정
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_FILENAME = "mnist-12.onnx"
MODEL_PATH = MODEL_DIR / MODEL_FILENAME

# GitHub ONNX Model Zoo 공식 MNIST 모델 다운로드 URL (기본 URL + LFS 미디어 대체 URL)
MODEL_URLS = [
    "https://github.com/onnx/models/raw/main/validated/vision/classification/mnist/model/mnist-12.onnx",
    "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mnist/model/mnist-12.onnx",
]

# 정상 ONNX 모델 파일 최소 크기 (Git LFS 포인터 텍스트 파일과 구분하기 위함)
MIN_VALID_MODEL_BYTES = 10_000


def _is_valid_onnx_file(path: Path) -> bool:
    """다운로드된 파일이 Git LFS 포인터가 아닌 실제 ONNX 바이너리인지 검증합니다."""
    if not path.exists() or path.stat().st_size < MIN_VALID_MODEL_BYTES:
        return False
    # 파일 앞부분이 Git LFS 포인터 문자열인지 확인
    with path.open("rb") as f:
        header = f.read(64)
    if header.startswith(b"version https://git-lfs.github.com"):
        return False
    return True


def download_model(model_path: Path = MODEL_PATH) -> Path:
    """
    MNIST ONNX 모델이 로컬에 없으면 GitHub ONNX Model Zoo에서 다운로드합니다.

    Args:
        model_path: 모델 파일을 저장할 경로

    Returns:
        검증된 로컬 모델 파일 경로
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # 이미 유효한 모델 파일이 존재하면 재다운로드 생략
    if _is_valid_onnx_file(model_path):
        return model_path

    temp_path = model_path.with_suffix(".onnx.tmp")
    last_error: Optional[Exception] = None

    for url in MODEL_URLS:
        try:
            response = requests.get(url, stream=True, timeout=30, allow_redirects=True)
            response.raise_for_status()

            with temp_path.open("wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

            if _is_valid_onnx_file(temp_path):
                temp_path.replace(model_path)
                return model_path
            else:
                temp_path.unlink(missing_ok=True)
                last_error = ValueError(f"유효하지 않은 ONNX 파일입니다 (URL: {url})")
        except Exception as exc:
            temp_path.unlink(missing_ok=True)
            last_error = exc

    raise RuntimeError(
        f"MNIST ONNX 모델 다운로드에 실패했습니다. 네트워크 연결을 확인해주세요. 원인: {last_error}"
    )


def load_onnx_session(model_path: Path = MODEL_PATH) -> ort.InferenceSession:
    """
    로컬에 저장된 ONNX 모델 파일을 ONNX Runtime CPU 세션으로 로드합니다.

    Args:
        model_path: ONNX 모델 파일 경로

    Returns:
        초기화된 onnxruntime.InferenceSession 객체
    """
    verified_path = download_model(model_path)
    session = ort.InferenceSession(
        str(verified_path),
        providers=["CPUExecutionProvider"],
    )
    return session


def _shift_to_center_of_mass(img_28: np.ndarray) -> np.ndarray:
    """
    28x28 흑백 이미지의 픽셀 질량 중심(Center of Mass)을
    MNIST 표준 중심 좌표(13.5, 13.5)로 평행 이동합니다.
    """
    total_mass = float(img_28.sum())
    if total_mass <= 0:
        return img_28

    # 행(y), 열(x) 좌표 그리드 생성 후 가중 평균 계산
    y_indices, x_indices = np.indices(img_28.shape)
    cy = float((y_indices * img_28).sum() / total_mass)
    cx = float((x_indices * img_28).sum() / total_mass)

    shift_y = int(round(13.5 - cy))
    shift_x = int(round(13.5 - cx))

    shifted = np.zeros_like(img_28)

    # 원본과 대상 영역의 겹치는 슬라이스 범위 계산
    src_y_start = max(0, -shift_y)
    src_y_end = min(28, 28 - shift_y)
    dst_y_start = max(0, shift_y)
    dst_y_end = min(28, 28 + shift_y)

    src_x_start = max(0, -shift_x)
    src_x_end = min(28, 28 - shift_x)
    dst_x_start = max(0, shift_x)
    dst_x_end = min(28, 28 + shift_x)

    if src_y_end > src_y_start and src_x_end > src_x_start:
        shifted[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = img_28[
            src_y_start:src_y_end, src_x_start:src_x_end
        ]

    return shifted


def preprocess_canvas_image(
    rgba_image: Optional[np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    streamlit-drawable-canvas의 RGBA 배열(H, W, 4)을
    MNIST ONNX 모델 입력 규격 (1, 1, 28, 28) float32 텐서로 전처리합니다.

    전처리 단계:
    1. RGBA -> 그레이스케일(L) 변환
    2. 그려진 스트로크의 바운딩 박스(Bounding Box) 추출 (빈 캔버스면 None 반환)
    3. 가로세로 비율을 유지하며 긴 변을 20px로 리사이즈 (LANCZOS 보간)
    4. 28x28 검은 배경 중앙에 배치 후 질량 중심 정렬 (MNIST 데이터셋 표준 규격)
    5. 픽셀 값을 [0.0, 1.0] 범위로 정규화하여 (1, 1, 28, 28) float32 텐서 생성

    Args:
        rgba_image: 캔버스에서 반환된 (H, W, 4) uint8/float 배열

    Returns:
        (input_tensor, preview_28x28_uint8) 튜플. 캔버스가 비어 있으면 (None, None).
    """
    if rgba_image is None:
        return None, None

    # 1. RGBA 배열을 PIL 이미지로 변환 후 흑백(L)으로 변환
    pil_gray = Image.fromarray(rgba_image.astype(np.uint8)).convert("L")
    gray_np = np.array(pil_gray, dtype=np.uint8)

    # 2. 그려진 픽셀 탐지 (임계값 15 이상을 유효 스트로크로 간주)
    coords = np.argwhere(gray_np > 15)
    if coords.size == 0:
        return None, None

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    # 3. 바운딩 박스 영역 크롭 후 비율을 유지하며 최대 20x20 크기로 리사이즈
    cropped = pil_gray.crop((int(x_min), int(y_min), int(x_max) + 1, int(y_max) + 1))
    width, height = cropped.size
    max_side = max(width, height)
    scale = 20.0 / max_side
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))

    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # 4. 28x28 캔버스 중앙에 배치 후 질량 중심 정렬
    canvas_28 = Image.new("L", (28, 28), color=0)
    paste_x = (28 - new_w) // 2
    paste_y = (28 - new_h) // 2
    canvas_28.paste(resized, (paste_x, paste_y))

    centered_28 = _shift_to_center_of_mass(np.array(canvas_28, dtype=np.uint8))

    # 5. [0.0, 1.0] 정규화 및 (1, 1, 28, 28) float32 텐서 변환
    normalized = centered_28.astype(np.float32) / 255.0
    input_tensor = normalized.reshape(1, 1, 28, 28)

    return input_tensor, centered_28


def softmax(logits: np.ndarray) -> np.ndarray:
    """수치적 안정성(Numerical Stability)을 보장하는 Softmax 확률 변환 함수."""
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def predict_digit(
    session: ort.InferenceSession,
    input_tensor: np.ndarray,
) -> Tuple[int, float, np.ndarray]:
    """
    전처리된 (1, 1, 28, 28) 텐서로 ONNX 모델 추론을 수행합니다.

    Args:
        session: ONNX Runtime InferenceSession
        input_tensor: (1, 1, 28, 28) float32 배열

    Returns:
        (예측된 숫자 레이블 0~9, 최고 확률 0~1, 길이 10의 클래스별 확률 배열)
    """
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_tensor})
    logits = np.asarray(outputs[0], dtype=np.float32).squeeze()

    probabilities = softmax(logits)
    predicted_label = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_label])

    return predicted_label, confidence, probabilities
