"""
MNIST 손글씨 숫자 인식 Streamlit 웹 서비스 (ONNX Runtime 기반).

화면 구성 (4대 핵심 영역):
1. 입력 캔버스: streamlit-drawable-canvas를 활용한 마우스 손글씨 입력
2. 전처리 이미지 표시: MNIST 규격(28x28, 중심 정렬, 정규화)으로 전처리된 결과 시각화
3. 모델 추론 결과: 0~9 클래스별 예측 확률 막대 차트 및 예측 숫자 표시
4. 이미지 저장소: 사용자가 저장한 손글씨 이미지, 예측 레이블, 확률 목록 표시 및 관리
"""

import io
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from model_utils import (
    MODEL_FILENAME,
    MODEL_PATH,
    load_onnx_session,
    predict_digit,
    preprocess_canvas_image,
)

# 이미지 저장소 영속화를 위한 로컬 디렉터리 설정
STORAGE_DIR = Path(__file__).resolve().parent / "saved_images"
METADATA_FILE = STORAGE_DIR / "gallery.json"


# ---------------------------------------------------------------------------
# 1. 페이지 설정 및 모델 캐싱
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MNIST 손글씨 숫자 인식 서비스",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="MNIST ONNX 모델을 다운로드하고 메모리에 로드하는 중입니다...")
def get_cached_onnx_session():
    """
    세션 간 모델 재로딩을 방지하기 위해 @st.cache_resource로
    ONNX Runtime 추론 세션을 캐싱합니다.
    """
    return load_onnx_session(MODEL_PATH)


# ---------------------------------------------------------------------------
# 2. 이미지 저장소(Gallery) 관리 유틸리티
# ---------------------------------------------------------------------------
def load_gallery_from_disk() -> List[Dict]:
    """디스크에 저장된 이미지 메타데이터 목록을 불러옵니다."""
    if not METADATA_FILE.exists():
        return []
    try:
        with METADATA_FILE.open("r", encoding="utf-8") as f:
            items = json.load(f)
        # 실제 이미지 파일이 존재하는 항목만 필터링
        return [item for item in items if (STORAGE_DIR / item["filename"]).exists()]
    except Exception:
        return []


def save_gallery_to_disk(items: List[Dict]) -> None:
    """이미지 메타데이터 목록을 JSON 파일로 저장합니다."""
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    with METADATA_FILE.open("w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def add_image_to_gallery(
    raw_rgba: np.ndarray,
    preprocessed_28: np.ndarray,
    predicted_label: int,
    confidence: float,
) -> Dict:
    """
    사용자가 그린 원본 캔버스 이미지와 전처리 결과를 저장소에 추가합니다.
    """
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    item_id = uuid.uuid4().hex[:8]
    filename = f"digit_{predicted_label}_{item_id}.png"
    preprocessed_filename = f"prep_{predicted_label}_{item_id}.png"

    # 원본 캔버스 이미지 및 28x28 전처리 이미지 저장
    Image.fromarray(raw_rgba.astype(np.uint8)).convert("RGB").save(STORAGE_DIR / filename)
    Image.fromarray(preprocessed_28.astype(np.uint8)).save(STORAGE_DIR / preprocessed_filename)

    entry = {
        "id": item_id,
        "filename": filename,
        "preprocessed_filename": preprocessed_filename,
        "label": int(predicted_label),
        "confidence": float(confidence),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    st.session_state["gallery"].insert(0, entry)
    save_gallery_to_disk(st.session_state["gallery"])
    return entry


def delete_gallery_item(item_id: str) -> None:
    """저장소에서 특정 이미지 항목을 삭제합니다."""
    remaining = []
    for item in st.session_state["gallery"]:
        if item["id"] == item_id:
            (STORAGE_DIR / item["filename"]).unlink(missing_ok=True)
            if "preprocessed_filename" in item:
                (STORAGE_DIR / item["preprocessed_filename"]).unlink(missing_ok=True)
        else:
            remaining.append(item)
    st.session_state["gallery"] = remaining
    save_gallery_to_disk(remaining)


def clear_gallery() -> None:
    """저장소의 모든 이미지를 초기화합니다."""
    for item in st.session_state["gallery"]:
        (STORAGE_DIR / item["filename"]).unlink(missing_ok=True)
        if "preprocessed_filename" in item:
            (STORAGE_DIR / item["preprocessed_filename"]).unlink(missing_ok=True)
    st.session_state["gallery"] = []
    save_gallery_to_disk([])


# 세션 상태 초기화
if "canvas_key" not in st.session_state:
    st.session_state["canvas_key"] = 0
if "gallery" not in st.session_state:
    st.session_state["gallery"] = load_gallery_from_disk()


# ---------------------------------------------------------------------------
# 3. 사이드바: 그리기 도구 및 모델 정보
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ 설정 및 모델 정보")
    stroke_width = st.slider(
        "펜 굵기 (px)",
        min_value=8,
        max_value=32,
        value=18,
        step=2,
        help="숫자가 너무 얇으면 28x28 축소 시 흐려질 수 있습니다. 16~22px를 권장합니다.",
    )

    st.divider()
    st.subheader("📦 ONNX 모델 상태")
    try:
        session = get_cached_onnx_session()
        input_meta = session.get_inputs()[0]
        output_meta = session.get_outputs()[0]
        model_size_kb = MODEL_PATH.stat().st_size / 1024 if MODEL_PATH.exists() else 0

        st.success("모델 로드 완료 (캐시 활성)")
        st.markdown(
            f"""
            - **모델 파일**: `{MODEL_FILENAME}` ({model_size_kb:.1f} KB)
            - **추론 엔진**: `ONNX Runtime (CPU)`
            - **입력 텐서**: `{input_meta.name}` `{input_meta.shape}`
            - **출력 텐서**: `{output_meta.name}` `{output_meta.shape}`
            """
        )
    except Exception as exc:
        st.error(f"모델을 불러오는 중 오류가 발생했습니다:\n{exc}")
        st.stop()

    st.divider()
    st.caption(
        "Model Source: [ONNX Model Zoo - MNIST](https://github.com/onnx/models/tree/main/validated/vision/classification/mnist/model)"
    )


# ---------------------------------------------------------------------------
# 4. 메인 헤더
# ---------------------------------------------------------------------------
st.title("🔢 MNIST 손글씨 숫자 인식 서비스")
st.markdown(
    "캔버스에 **0부터 9까지의 숫자**를 마우스로 그려보세요. "
    "실시간으로 MNIST 규격(28×28) 전처리 과정을 확인하고 ONNX 모델의 예측 확률을 분석할 수 있습니다."
)

# 상단 3개 영역 배치: [1. 입력 캔버스] | [2. 전처리 이미지] | [3. 모델 추론 결과]
col_canvas, col_prep, col_result = st.columns([1.2, 0.9, 1.4], gap="medium")

# ---------------------------------------------------------------------------
# 영역 1: 입력 캔버스 (streamlit-drawable-canvas)
# ---------------------------------------------------------------------------
with col_canvas:
    st.subheader("1. 입력 캔버스")
    st.caption("검은 배경 위에 흰색 펜으로 숫자를 크게 그려주세요.")

    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 1.0)",
        stroke_width=stroke_width,
        stroke_color="#FFFFFF",
        background_color="#000000",
        update_streamlit=True,
        height=280,
        width=280,
        drawing_mode="freedraw",
        point_display_radius=0,
        key=f"mnist_canvas_{st.session_state['canvas_key']}",
    )

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        save_clicked = st.button(
            "💾 저장",
            type="primary",
            use_container_width=True,
        )
    with btn_col2:
        if st.button("🧹 지우기", use_container_width=True):
            st.session_state["canvas_key"] += 1
            st.rerun()

# 전처리 및 추론 실행
input_tensor, preprocessed_28 = preprocess_canvas_image(canvas_result.image_data)
predicted_label = None
confidence = None
probabilities = None

if input_tensor is not None:
    predicted_label, confidence, probabilities = predict_digit(session, input_tensor)

# 저장 버튼 처리
if save_clicked:
    if input_tensor is None or predicted_label is None:
        st.toast("먼저 캔버스에 숫자를 그려주세요!", icon="⚠️")
    else:
        add_image_to_gallery(
            raw_rgba=canvas_result.image_data,
            preprocessed_28=preprocessed_28,
            predicted_label=predicted_label,
            confidence=confidence,
        )
        st.toast(
            f"예측 결과 '{predicted_label}' ({confidence * 100:.1f}%) 이미지를 저장했습니다!",
            icon="✅",
        )

# ---------------------------------------------------------------------------
# 영역 2: 전처리 이미지 표시
# ---------------------------------------------------------------------------
with col_prep:
    st.subheader("2. 전처리 이미지")
    st.caption("모델 입력용 28×28 흑백 · 중심 정렬 결과")

    if preprocessed_28 is not None:
        # 28x28 이미지를 픽셀 경계가 선명하게 보이도록 NEAREST 보간으로 확대 표시
        preview_large = Image.fromarray(preprocessed_28, mode="L").resize(
            (224, 224), Image.Resampling.NEAREST
        )
        st.image(
            preview_large,
            caption="전처리된 28×28 입력 이미지",
            use_column_width=True,
        )
        st.markdown(
            f"""
            - **텐서 Shape**: `{tuple(input_tensor.shape)}`
            - **데이터 타입**: `{input_tensor.dtype}`
            - **정규화 범위**: `{float(input_tensor.min()):.2f}` ~ `{float(input_tensor.max()):.2f}`
            """
        )
    else:
        st.info("캔버스에 숫자를 그리면\n28×28 전처리 결과가 표시됩니다.")
        st.markdown(
            """
            **전처리 파이프라인**
            1. 흑백(Grayscale) 변환
            2. 바운딩 박스(Bounding Box) 크롭
            3. 비율 유지 20×20 리사이즈
            4. 28×28 질량 중심 정렬
            5. `[0, 1]` Float32 정규화
            """
        )

# ---------------------------------------------------------------------------
# 영역 3: 모델 추론 결과 (예측 레이블 + 0~9 확률 막대 차트)
# ---------------------------------------------------------------------------
with col_result:
    st.subheader("3. 모델 추론 결과")
    st.caption("0부터 9까지 각 숫자 레이블에 대한 예측 확률")

    if probabilities is not None and predicted_label is not None:
        metric_col1, metric_col2 = st.columns(2)
        with metric_col1:
            st.metric(label="예측된 숫자", value=f"{predicted_label}")
        with metric_col2:
            st.metric(label="신뢰도 (확률)", value=f"{confidence * 100:.2f}%")

        # Altair 막대 차트용 DataFrame 구성
        prob_df = pd.DataFrame(
            {
                "숫자": [str(i) for i in range(10)],
                "확률(%)": [round(float(p) * 100, 2) for p in probabilities],
                "최고예측": [i == predicted_label for i in range(10)],
            }
        )

        chart = (
            alt.Chart(prob_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X(
                    "숫자:N",
                    sort=[str(i) for i in range(10)],
                    title="숫자 레이블 (0~9)",
                    axis=alt.Axis(labelAngle=0),
                ),
                y=alt.Y("확률(%):Q", scale=alt.Scale(domain=[0, 100]), title="예측 확률 (%)"),
                color=alt.condition(
                    alt.datum["최고예측"],
                    alt.value("#2563EB"),
                    alt.value("#CBD5E1"),
                ),
                tooltip=[
                    alt.Tooltip("숫자:N", title="레이블"),
                    alt.Tooltip("확률(%):Q", title="확률 (%)", format=".2f"),
                ],
            )
            .properties(height=250)
        )
        st.altair_chart(chart, use_container_width=True)
    else:
        # 초기 빈 상태에서도 0~9 축 구조를 미리 보여줌
        empty_df = pd.DataFrame(
            {"숫자": [str(i) for i in range(10)], "확률(%)": [0.0] * 10}
        )
        st.info("캔버스에 숫자를 그리면 실시간 추론 결과와 확률 차트가 표시됩니다.")
        empty_chart = (
            alt.Chart(empty_df)
            .mark_bar()
            .encode(
                x=alt.X(
                    "숫자:N",
                    sort=[str(i) for i in range(10)],
                    title="숫자 레이블 (0~9)",
                    axis=alt.Axis(labelAngle=0),
                ),
                y=alt.Y("확률(%):Q", scale=alt.Scale(domain=[0, 100]), title="예측 확률 (%)"),
            )
            .properties(height=220)
        )
        st.altair_chart(empty_chart, use_container_width=True)


# ---------------------------------------------------------------------------
# 영역 4: 이미지 저장소 (Saved Image Gallery)
# ---------------------------------------------------------------------------
st.divider()
gallery_header_col, gallery_action_col = st.columns([4, 1])
with gallery_header_col:
    st.subheader(f"4. 이미지 저장소 ({len(st.session_state['gallery'])}개 저장됨)")
    st.caption("저장한 손글씨 이미지와 해당 시점의 예측 레이블 및 확률을 확인할 수 있습니다.")
with gallery_action_col:
    if st.session_state["gallery"]:
        if st.button("🗑️ 전체 삭제", use_container_width=True):
            clear_gallery()
            st.rerun()

if not st.session_state["gallery"]:
    st.info(
        "아직 저장된 이미지가 없습니다. 위 캔버스에 숫자를 그린 뒤 **[💾 저장소에 저장]** 버튼을 눌러보세요."
    )
else:
    # 한 줄에 4개씩 카드 형태로 렌더링
    cols_per_row = 4
    gallery_items = st.session_state["gallery"]
    for row_start in range(0, len(gallery_items), cols_per_row):
        row_cols = st.columns(cols_per_row, gap="medium")
        for col_idx, item in enumerate(gallery_items[row_start : row_start + cols_per_row]):
            with row_cols[col_idx]:
                with st.container(border=True):
                    img_path = STORAGE_DIR / item["filename"]
                    if img_path.exists():
                        st.image(str(img_path), use_column_width=True)
                    st.markdown(
                        f"**예측 숫자: `{item['label']}`** &nbsp;|&nbsp; "
                        f"확률: **`{item['confidence'] * 100:.2f}%`**"
                    )
                    st.caption(f"저장 시각: {item['timestamp']}")
                    if st.button(
                        "삭제",
                        key=f"del_{item['id']}",
                        use_container_width=True,
                    ):
                        delete_gallery_item(item["id"])
                        st.rerun()
