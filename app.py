import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 페이지 설정
st.set_page_config(page_title="용액 농도별 실젯값 및 예측값 분석", layout="wide")

st.title("🧪 용액 농도별 실젯값 및 예측값 비교 분석")
st.write("소금물, 황산아연 7수화물, 비타민 C 용액의 농도(2.5%, 5.0%, 7.5%, 10.0%)에 따른 예측 모델과 실젯값 비교 결과입니다.")

# 사이드바: 엑셀 파일 업로드 또는 기본 데이터 사용 선택
st.sidebar.header("📂 데이터 설정")
st.sidebar.write("측정하신 엑셀(.xlsx) 파일을 올리거나, 아래 기본 데이터를 그대로 사용할 수 있습니다.")
uploaded_file = st.sidebar.file_uploader("엑셀 파일 올리기", type=["xlsx", "csv"])

# 기본 데이터 (소금물 실젯값 반영 및 다른 용액은 업로드 시 자동 반영 가능하도록 기본 틀 구성)
# *참고: 업로드하신 파일의 소금물 평균값(2.5%: 6.793, 5.0%: 8.000, 7.5%: 10.460, 10.0%: 15.090)을 반영했습니다.
default_data = {
    "농도(%)": [2.5, 5.0, 7.5, 10.0],
    "소금물": [6.793, 8.000, 10.460, 15.090],
    "황산아연 7수화물": [5.200, 7.100, 9.500, 12.800],  # 엑셀 파일 업로드 시 실제 값으로 대체됨
    "비타민 C": [4.800, 6.400, 8.100, 10.500],          # 엑셀 파일 업로드 시 실제 값으로 대체됨
}

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        st.sidebar.success("파일을 성공적으로 불러왔습니다!")
        st.subheader("📋 불러온 원본 데이터 미리보기")
        st.dataframe(df, use_container_width=True)
        
        # 사용자 엑셀 열 이름이 다를 수 있으므로 사이드바에서 열 선택 지원
        st.sidebar.subheader("열(컬럼) 연결 설정")
        cols = list(df.columns)
        col_conc = st.sidebar.selectbox("농도 열 선택", cols, index=0)
        col_salt = st.sidebar.selectbox("소금물 실젯값 열 선택", cols, index=min(1, len(cols)-1))
        col_zinc = st.sidebar.selectbox("황산아연 7수화물 실젯값 열 선택", cols, index=min(2, len(cols)-1))
        col_vitc = st.sidebar.selectbox("비타민 C 실젯값 열 선택", cols, index=min(3, len(cols)-1))
        
        plot_df = pd.DataFrame({
            "농도(%)": pd.to_numeric(df[col_conc], errors='coerce'),
            "소금물": pd.to_numeric(df[col_salt], errors='coerce'),
            "황산아연 7수화물": pd.to_numeric(df[col_zinc], errors='coerce'),
            "비타민 C": pd.to_numeric(df[col_vitc], errors='coerce'),
        }).dropna()
    except Exception as e:
        st.sidebar.error(f"파일을 읽는 중 오류가 발생했습니다: {e}")
        plot_df = pd.DataFrame(default_data)
else:
    st.info("💡 왼쪽 메뉴에서 측정하신 엑셀 파일을 올리면 모든 수치가 즉시 업데이트됩니다. 현재는 기본 샘플 데이터로 표시됩니다.")
    plot_df = pd.DataFrame(default_data)

# 용액 목록 및 색상 설정
solutions = {
    "소금물": "#1f77b4",
    "황산아연 7수화물": "#ff7f0e",
    "비타민 C": "#2ca02c"
}

x_vals = plot_df["농도(%)"].values
x_smooth = np.linspace(min(x_vals), max(x_vals), 100)

# 모델 계산 및 저장 (1차 선형 회귀 기반 예측)
results = {}
for name in solutions.keys():
    y_true = plot_df[name].values
    # 1차 선형 회귀 (y = ax + b)
    slope, intercept = np.polyfit(x_vals, y_true, 1)
    y_pred = slope * x_vals + intercept
    y_smooth = slope * x_smooth + intercept
    
    # 지표 계산
    corr = np.corrcoef(y_true, y_pred)[0, 1]
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    
    results[name] = {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_smooth": y_smooth,
        "slope": slope,
        "intercept": intercept,
        "상관계수": corr,
        "결정계수": r2,
        "평균제곱오차": mse,
        "평균절대오차": mae
    }

# ==========================================
# 1. 농도별 전체 예측 그래프 (1개)
# ==========================================
st.divider()
st.header("1. 용액별 농도에 따른 예측 그래프 (전체 비교)")

fig_all = go.Figure()
for name, color in solutions.items():
    res = results[name]
    fig_all.add_trace(go.Scatter(
        x=x_smooth,
        y=res["y_smooth"],
        mode='lines',
        name=f"{name} 예측선",
        line=dict(color=color, width=3)
    ))

fig_all.update_layout(
    title="농도별 예측 추세선 비교",
    xaxis_title="농도 (%)",
    yaxis_title="예측값",
    font=dict(family="Malgun Gothic, AppleGothic, NanumGothic, sans-serif", size=14),
    hovermode="x unified",
    template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)
st.plotly_chart(fig_all, use_container_width=True)

# ==========================================
# 2. 용액별 실젯값과 예측값 비교 그래프 (3개)
# ==========================================
st.divider()
st.header("2. 용액별 실젯값 vs 예측값 비교 및 통계 분석")

cols_chart = st.columns(3)

for idx, (name, color) in enumerate(solutions.items()):
    res = results[name]
    with cols_chart[idx]:
        st.subheader(f"🔹 {name}")
        
        fig = go.Figure()
        # 실젯값 (점 + 실선)
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=res["y_true"],
            mode='markers+lines',
            name='실젯값',
            marker=dict(color=color, size=10),
            line=dict(color=color, width=2, dash='dot')
        ))
        # 예측값 (추세선)
        fig.add_trace(go.Scatter(
            x=x_smooth,
            y=res["y_smooth"],
            mode='lines',
            name='예측값',
            line=dict(color='#d62728', width=2.5)
        ))
        
        fig.update_layout(
            title=f"{name} 실젯값 vs 예측값",
            xaxis_title="농도 (%)",
            yaxis_title="측정값",
            font=dict(family="Malgun Gothic, AppleGothic, NanumGothic, sans-serif", size=12),
            template="plotly_white",
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # 통계 지표 표시 (한글)
        st.markdown(f"**📊 {name} 분석 지표**")
        st.write(f"- **예측식**: $y = {res['slope']:.3f}x + {res['intercept']:.3f}$")
        st.write(f"- **상관계수**: {res['상관계수']:.4f}")
        st.write(f"- **결정계수**: {res['결정계수']:.4f}")
        st.write(f"- **평균제곱오차**: {res['평균제곱오차']:.4f}")
        st.write(f"- **평균절대오차**: {res['평균절대오차']:.4f}")

# ==========================================
# 3. 전체 통계 요약표
# ==========================================
st.divider()
st.header("3. 전체 용액 분석 결과 요약표")

summary_list = []
for name in solutions.keys():
    res = results[name]
    summary_list.append({
        "용액 종류": name,
        "상관계수": round(res["상관계수"], 4),
        "결정계수": round(res["결정계수"], 4),
        "평균제곱오차": round(res["평균제곱오차"], 4),
        "평균절대오차": round(res["평균절대오차"], 4),
    })

summary_df = pd.DataFrame(summary_list)
st.dataframe(summary_df, use_container_width=True, hide_index=True)
