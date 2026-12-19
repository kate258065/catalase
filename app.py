
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf

st.set_page_config(
    page_title="카탈레이스 효소 활성 분석",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 카탈레이스 효소 활성 회귀 분석")
st.title("Catalase Enzyme Activity Regression Analysis")

st.write("실제 실험 측정값을 이용한 농도별 효소 반응 시간 분석")
st.write("Regression analysis using actual experimental measurements")

# ==================================
# 1. 실제 실험 데이터
# ==================================

raw_data = {
    "황산아연 7수화물": {
        2.5: [3.39, 3.45, 3.59],
        5.0: [3.68, 4.03, 3.73],
        7.5: [4.83, 4.45, 3.96],
        10.0: [4.09, 5.48, 5.79]
    },
    "비타민 C": {
        2.5: [4.91, 3.96, 3.54],
        5.0: [5.29, 5.14, 5.19],
        7.5: [10.44, 8.76, 9.13],
        10.0: [17.15, 13.94, 14.23]
    },
    "소금물": {
        2.5: [6.56, 6.33, 7.49],
        5.0: [7.18, 9.33, 7.49],
        7.5: [9.88, 11.86, 9.64],
        10.0: [16.91, 14.38, 13.98]
    },
    "증류수(대조군)": {
        0.0: [2.83, 1.73, 2.88]
    }
}

records = []

for compound, concentrations in raw_data.items():
    for concentration, times in concentrations.items():
        for i, time in enumerate(times):
            records.append({
                "compound": compound,
                "concentration": concentration,
                "rise_time": time,
                "replicate": i + 1
            })

df = pd.DataFrame(records)

# ==================================
# 2. 제목 및 실험 데이터
# ==================================

st.header("1. 실제 실험 데이터 | Experimental Data")

st.dataframe(
    df.rename(columns={
        "compound": "물질 | Compound",
        "concentration": "농도 | Concentration (%)",
        "rise_time": "측정 시간 | Measured Time",
        "replicate": "반복 | Replicate"
    }),
    use_container_width=True
)

# ==================================
# 3. 평균 및 표준편차
# ==================================

summary = df.groupby(
    ["compound", "concentration"]
).agg(
    mean_time=("rise_time", "mean"),
    std_time=("rise_time", "std"),
    count=("rise_time", "count")
).reset_index()

st.header("2. 평균 측정 시간 | Mean Measurement Time")

st.dataframe(
    summary.rename(columns={
        "compound": "물질 | Compound",
        "concentration": "농도 | Concentration (%)",
        "mean_time": "평균 시간 | Mean Time",
        "std_time": "표준편차 | Standard Deviation",
        "count": "측정 횟수 | Count"
    }).round(3),
    use_container_width=True
)

# ==================================
# 4. 농도별 평균 시간 그래프
# ==================================

st.header("3. 농도에 따른 부상 시간 변화")
st.subheader("Rise Time by Concentration")

plot_data = summary[
    summary["compound"] != "증류수(대조군)"
].copy()

fig = px.line(
    plot_data,
    x="concentration",
    y="mean_time",
    color="compound",
    markers=True,
    error_y="std_time",
    title="농도별 평균 부상 시간 | Mean Rise Time by Concentration",
    labels={
        "concentration": "농도 (%) | Concentration (%)",
        "mean_time": "평균 측정 시간 | Mean Time",
        "compound": "물질 | Compound"
    },
    color_discrete_sequence=[
        "#2878B5",
        "#F28E2B",
        "#2CA02C"
    ]
)

fig.update_traces(
    hovertemplate=
    "<b>%{fullData.name}</b><br>" +
    "농도 | Concentration: %{x}%<br>" +
    "평균 시간 | Mean time: %{y:.2f}<br>" +
    "<extra></extra>"
)

fig.update_layout(
    template="plotly_white",
    hovermode="closest",
    legend_title_text="물질 | Compound"
)

st.plotly_chart(fig, use_container_width=True)

# ==================================
# 5. 회귀 분석
# ==================================

st.header("4. 회귀 분석 | Regression Analysis")

# 농도와 물질 종류의 관계 분석
model = smf.ols(
    "rise_time ~ C(compound) * concentration",
    data=df
).fit()

col1, col2, col3 = st.columns(3)

col1.metric(
    "결정계수 | R-squared",
    f"{model.rsquared:.4f}"
)

col2.metric(
    "수정 결정계수 | Adjusted R²",
    f"{model.rsquared_adj:.4f}"
)

col3.metric(
    "RMSE",
    f"{np.sqrt(model.mse_resid):.4f}"
)

with st.expander("회귀 분석 상세 결과 보기 | Regression Details"):
    st.text(model.summary().as_text())

# ==================================
# 6. 실제값과 예측값 비교
# ==================================

st.header("5. 실제 측정값과 예측값 비교")
st.subheader("Measured vs Predicted Values")

df["predicted"] = model.predict(df)

fig2 = px.scatter(
    df,
    x="rise_time",
    y="predicted",
    color="compound",
    hover_data={
        "concentration": True,
        "replicate": True,
        "rise_time": ":.2f",
        "predicted": ":.2f"
    },
    labels={
        "rise_time": "실제 측정값 | Actual Value",
        "predicted": "회귀 예측값 | Predicted Value",
        "compound": "물질 | Compound",
        "concentration": "농도 (%)",
        "replicate": "반복 횟수"
    },
    title="실제값과 회귀 예측값 비교"
)

minimum = min(df["rise_time"].min(), df["predicted"].min())
maximum = max(df["rise_time"].max(), df["predicted"].max())

fig2.add_trace(
    go.Scatter(
        x=[minimum, maximum],
        y=[minimum, maximum],
        mode="lines",
        name="이상적인 예측선 | Ideal Prediction",
        line=dict(dash="dash")
    )
)

fig2.update_layout(
    template="plotly_white",
    hovermode="closest"
)

st.plotly_chart(fig2, use_container_width=True)

# ==================================
# 7. 분석 해석
# ==================================

st.header("6. 실험 결과 해석 | Interpretation")

st.write("""
- 결정계수(R²): 회귀 모델이 측정값의 변동을 얼마나 설명하는지 나타냅니다.
- RMSE: 실제 측정값과 회귀 예측값 사이의 오차 크기를 나타냅니다.
- 농도별 그래프: 농도 변화에 따라 측정 시간이 어떻게 달라지는지 비교합니다.
""")

st.warning("""
이 분석은 농도와 물질 종류에 따른 측정 시간의 관계를 분석합니다.
측정 시간이 길어졌다고 해서 효소 자체가 직접 저해되었다고
확정할 수는 없습니다.
""")

st.caption(
    "분석 자료: 사용자가 제공한 과학융합탐구 실험 기록표"
)
