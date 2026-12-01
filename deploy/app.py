import streamlit as st
import pandas as pd
import numpy as np
import time
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OrdinalEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor

st.set_page_config(
    page_title="전국 도서관 빅데이터 도서 추천 & 수요 예측 시스템",
    page_icon="📚",
    layout="wide"
)

st.title("📚 전국 도서관 빅데이터 기반 지역별 맞춤형 도서 추천 및 대출 수요 예측")
st.markdown("데이터과학 머신러닝 프로젝트 | **최종 선정 모델:** `HistGradientBoostingRegressor` (Test $R^2 = 0.8546$)")
st.divider()

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
BASE_COLS = ['지역', 'KDC_대분류', '출판사']

def find_csv(filename):
    for root in [BASE_DIR, REPO_ROOT]:
        matches = list(root.rglob(filename))
        if matches:
            return matches[0]
    return None

def add_features(raw_d):
    d = raw_d[[c for c in BASE_COLS if c in raw_d.columns]].copy()

    year_col = next((c for c in ['출판년도', '발행년도', '출판연도'] if c in raw_d.columns), None)
    if year_col:
        yr = pd.to_numeric(raw_d[year_col], errors='coerce')
        d['출판경과연수'] = 2026 - yr
        d['신간구분'] = pd.cut(
            d['출판경과연수'],
            bins=[-10, 2, 5, 10, 100],
            labels=['최신간(2년이내)', '준신간(3~5년)', '구간(6~10년)', '장기구간(10년초과)']
        ).astype(object)
        d['출판년도_결측'] = yr.isna().astype(int)

    title_col = next((c for c in ['서명', '도서명', '제목'] if c in raw_d.columns), None)
    if title_col:
        title = raw_d[title_col].fillna('').astype(str)
        d['서명_길이'] = title.str.len()
        d['시리즈_여부'] = title.str.contains(r'\d+\s*권|\d+\s*편|상권|하권|세트', regex=True).astype(int)
        d['부제_여부'] = title.str.contains(r':|-|\(', regex=True).astype(int)

    if '출판사' in raw_d.columns:
        d['출판사_결측'] = raw_d['출판사'].isna().astype(int)

    return d

@st.cache_resource
def load_data_and_train():
    train_path = find_csv('train_dataset.csv')
    test_path = find_csv('test_dataset.csv')

    if train_path is None or test_path is None:
        all_files = [str(p.relative_to(REPO_ROOT)) for p in REPO_ROOT.rglob('*') if p.is_file()]
        st.error(f"CSV 데이터 파일을 찾을 수 없습니다. 현재 GitHub 저장소 파일 목록: {all_files}")
        st.stop()

    train_df = pd.read_csv(train_path, encoding='utf-8-sig').dropna(subset=['대출건수'])
    test_df = pd.read_csv(test_path, encoding='utf-8-sig').dropna(subset=['대출건수'])

    X_train = train_df.drop(columns=['대출건수'])
    y_train = train_df['대출건수'].to_numpy()

    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), make_column_selector(dtype_include=np.number)),
        ("cat", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        ), make_column_selector(dtype_exclude=np.number)),
    ])

    model = make_pipeline(
        FunctionTransformer(add_features),
        prep,
        HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_depth=6, l2_regularization=1.0, random_state=42
        )
    )
    model.fit(X_train, y_train)

    full_catalog = pd.concat([train_df, test_df], ignore_index=True).drop_duplicates(subset=['서명', '지역'])
    full_catalog['예측_수요점수'] = np.clip(model.predict(full_catalog.drop(columns=['대출건수'])), 0, None)

    return model, full_catalog

with st.spinner("머신러닝 모델 및 도서관 빅데이터 로딩 중..."):
    model, full_catalog = load_data_and_train()

KDC_MAP = {
    "전체": None,
    "0.0 (총류)": "0",
    "1.0 (철학)": "1",
    "2.0 (종교)": "2",
    "3.0 (사회과학)": "3",
    "4.0 (자연과학)": "4",
    "5.0 (기술과학)": "5",
    "6.0 (예술)": "6",
    "7.0 (언어)": "7",
    "8.0 (문학)": "8",
    "9.0 (역사)": "9"
}

tab1, tab2 = st.tabs(["🎯 지역별 맞춤형 도서 추천", "📈 도서 대출 수요 실시간 예측기"])

with tab1:
    st.subheader("지역 및 관심 분야(KDC) 기반 맞춤형 추천 TOP N")
    col1, col2, col3 = st.columns([2, 2, 1])

    regions = sorted(full_catalog['지역'].dropna().unique().tolist())
    top_region = full_catalog['지역'].value_counts().index[0]
    default_idx = regions.index(top_region) if top_region in regions else 0

    with col1:
        selected_region = st.selectbox("📍 지역 선택", regions, index=default_idx)
    with col2:
        selected_kdc_label = st.selectbox("📖 KDC 주제 분류 선택", list(KDC_MAP.keys()), index=0)
    with col3:
        top_n = st.slider("추천 도서 수", min_value=3, max_value=15, value=5)

    start_time = time.time()
    kdc_val = KDC_MAP[selected_kdc_label]

    sub = full_catalog[full_catalog['지역'].astype(str) == selected_region].copy()
    if kdc_val is not None:
        sub = sub[sub['KDC_대분류'].astype(str).str.strip().str.startswith(kdc_val)]

    if len(sub) >= top_n:
        sub['추천_종합점수'] = (0.5 * sub['대출건수'] + 0.5 * sub['예측_수요점수']).round(1)
        rec_df = sub.sort_values('추천_종합점수', ascending=False).head(top_n)
        mode_msg = f"✅ **{selected_region}** 지역의 실제 대출 데이터와 AI 수요 예측 점수를 결합하여 산출했습니다."
    else:
        pool = full_catalog.drop_duplicates(subset=['서명']).copy()
        if kdc_val is not None:
            filtered_pool = pool[pool['KDC_대분류'].astype(str).str.strip().str.startswith(kdc_val)]
            if len(filtered_pool) > 0:
                pool = filtered_pool
                mode_msg = f"💡 **{selected_region}** 지역의 해당 분류 데이터가 부족하여 **Cold-Start AI 수요 예측 모드**로 추천합니다."
            else:
                mode_msg = f"ℹ️ 해당 KDC 분류의 등록 도서가 없어 **{selected_region}** 지역 기준 전체 인기 도서 AI 수요 예측 결과로 대체 추천합니다."
        else:
            mode_msg = f"💡 **{selected_region}** 지역의 데이터가 부족하여 **Cold-Start AI 수요 예측 모드**로 추천합니다."

        pool['지역'] = selected_region
        pool['예측_수요점수'] = np.clip(model.predict(pool.drop(columns=['대출건수', '예측_수요점수'], errors='ignore')), 0, None)
        pool['추천_종합점수'] = pool['예측_수요점수'].round(1)
        rec_df = pool.sort_values('추천_종합점수', ascending=False).head(top_n)

    elapsed = time.time() - start_time
    st.info(f"{mode_msg} (응답 시간: **{elapsed:.3f}초**)")

    show_cols = [c for c in ['서명', '저자', '출판사', '출판년도', 'KDC_대분류', '대출건수', '예측_수요점수', '추천_종합점수'] if c in rec_df.columns]
    display_df = rec_df[show_cols].reset_index(drop=True)
    display_df.index = display_df.index + 1
    st.dataframe(display_df, use_container_width=True)

    st.markdown("#### 📊 추천 도서별 AI 예측 수요 vs 추천 종합점수 비교")
    chart_df = display_df.set_index('서명')[['예측_수요점수', '추천_종합점수']]
    st.bar_chart(chart_df)

with tab2:
    st.subheader("사서 및 도서관 담당자용: 신규 입고 도서 예상 대출건수 시뮬레이터")
    st.caption("도서 서지 정보와 대상 지역을 입력하면 학습된 HistGradientBoosting 모델이 예상 대출 수요를 즉시 계산합니다.")

    c1, c2 = st.columns(2)
    with c1:
        in_title = st.text_input("도서명 (서명)", value="작별하지 않는다 :한강 장편소설")
        in_region = st.selectbox("입고 예정 지역", regions, index=default_idx, key="pred_region")
        in_publisher = st.text_input("출판사", value="문학동네")
    with c2:
        in_kdc = st.selectbox("KDC 대분류", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], index=8)
        in_year = st.number_input("출판년도", min_value=1980, max_value=2026, value=2025)

    if st.button("🚀 예상 대출건수 예측 실행", type="primary"):
        t0 = time.time()
        input_df = pd.DataFrame([{
            '지역': in_region,
            'KDC_대분류': in_kdc,
            '출판사': in_publisher,
            '출판년도': in_year,
            '서명': in_title
        }])
        pred_val = float(np.clip(model.predict(input_df)[0], 0, None))
        dt = time.time() - t0

        m1, m2, m3 = st.columns(3)
        m1.metric("예상 대출건수", f"{pred_val:,.1f} 건")
        m2.metric("적용 파생변수(출판경과)", f"{2026 - in_year} 년")
        m3.metric("추론 소요 시간", f"{dt:.3f} 초")
