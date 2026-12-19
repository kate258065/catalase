
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf

# ---------------------------
# 기본 화면 설정
# ---------------------------
st.set_page_config(
    page_title="카탈레이스 효소 활성 분석",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 카탈레이스 효소 활성 회귀 분석")
st.title("Catalase Enzyme Activity Regression Analysis")

st.write(
    "물질의 종류와 농도에 따른 카탈레이스 반응 시간 비교"
)
st.write(
    "Comparison of catalase reaction time by substance and concentration"
)

st.warning(
    "현재 데이터는 프로그램 작동을 위한 가상 데이터입니다. "
    "실제 실험 결과가 아닙니다."
)

# ---------------------------
# 1. 가상 실험 데이터
# ---------------------------
data = []

compounds = {
    "소금물 (Salt Water)": [10, 11, 12, 13],
    "황산아연 7수화물 (Zinc Sulfate Heptahydrate)": [12, 14, 16, 18],
    "비타민 C (Vitamin C)": [11, 12, 13, 14]
}

concentrations = [2.5, 5, 7.5, 10]

for compound, times in compounds.items():
    for concentration, time in zip(concentrations, times):
        for replicate in range(1, 4):
            data.append({
                "compound": compound,
                "concentration_percent": concentration,
                "rise_time_seconds": time + (replicate - 2) * 0.5,
                "replicate": replicate
            })

df = pd.DataFrame(data)

# ---------------------------
# 2. 분자량과 몰농도
# ---------------------------
weights = {
    "소금물 (Salt Water)": 58.44,
    "황산아연 7수화물 (Zinc Sulfate Heptahydrate)": 287.54,
    "비타민 C (Vitamin C)": 176.12
}

def convert_to_mM(row):
    return (
        row["concentration_percent"] * 10
        / weights[row["compound"]] * 1000
    )

df["molarity_mM"] = df.apply(convert_to_mM, axis=1)

# ---------------------------
# 3. 실험 데이터
# ---------------------------
st.header("1. 실험 데이터 | Experimental Data")

st.dataframe(
    df.rename(columns={
        "compound": "물질 (Compound)",
        "concentration_percent": "농도 (%)",
        "rise_time_seconds": "부상 시간 (초)",
        "replicate": "반복 횟수",
        "molarity_mM": "몰농도 (mM)"
    }),
    use_container_width=True
)

# ---------------------------
# 4. 평균 부상 시간
# ---------------------------
summary = df.groupby(
    ["compound", "concentration_percent"]
).agg(
    mean_time=("rise_time_seconds", "mean"),
    std_time=("rise_time_seconds", "std"),
    count=("rise_time_seconds", "count")
).reset_index()

st.header("2. 평균 부상 시간 | Mean Rise Time")

st.dataframe(
    summary.rename(columns={
        "compound": "물질 (Compound)",
        "concentration_percent": "농도 (%)",
        "mean_time": "평균 부상 시간 (초)",
        "std_time": "표준편차",
        "count": "측정 횟수"
    }),
    use_container_width=True
)

# ---------------------------
# 5. 농도별 부상 시간 그래프
# ---------------------------
st.header("3. 농도에 따른 부상 시간 변화")
st.subheader("Rise Time by Concentration")

fig = px.line(
    summary,
    x="concentration_percent",
    y="mean_time",
    color="compound",
    markers=True,
    error_y="std_time",
    labels={
        "concentration_percent": "농도 (%) | Concentration (%)",
        "mean_time": "평균 부상 시간 (초) | Mean Rise Time (s)",
        "compound": "물질 | Compound"
    },
    title="농도에 따른 카탈레이스 반응 시간 | Catalase Reaction Time"
)

fig.update_traces(
    hovertemplate=
    "<b>%{fullData.name}</b><br>" +
    "농도 | Concentration: %{x}%<br>" +
    "평균 부상 시간 | Mean rise time: %{y:.2f}초<br>" +
    "<extra></extra>"
)

fig.update_layout(
    hovermode="closest",
    legend_title_text="물질 | Compound",
    template="plotly_white"
)

st.plotly_chart(fig, use_container_width=True)

# ---------------------------
# 6. 회귀 분석
# ---------------------------
st.header("4. 회귀 분석 | Regression Analysis")

model = smf.ols(
    "rise_time_seconds ~ C(compound) * molarity_mM",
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
    "평균제곱근오차 | RMSE",
    f"{np.sqrt(model.mse_resid):.4f}"
)

with st.expander("회귀 분석 상세 결과 보기 | View Regression Details"):
    st.text(model.summary().as_text())

# ---------------------------
# 7. 예측값과 측정값 비교
# ---------------------------
st.header("5. 예측값과 측정값 비교")
st.subheader("Measured vs Predicted Values")

df["predicted"] = model.predict(df)

fig2 = px.scatter(
    df,
    x="rise_time_seconds",
    y="predicted",
    color="compound",
    hover_data={
        "concentration_percent": True,
        "molarity_mM": ":.2f",
        "replicate": True,
        "rise_time_seconds": ":.2f",
        "predicted": ":.2f"
    },
    labels={
        "rise_time_seconds": "실제 측정값 (초) | Measured Time (s)",
        "predicted": "회귀 예측값 (초) | Predicted Time (s)",
        "compound": "물질 | Compound",
        "concentration_percent": "농도 (%)",
        "molarity_mM": "몰농도 (mM)",
        "replicate": "반복 횟수"
    },
    title="실제 측정값과 회귀 예측값 비교"
)

minimum = min(
    df["rise_time_seconds"].min(),
    df["predicted"].min()
)

maximum = max(
    df["rise_time_seconds"].max(),
    df["predicted"].max()
)

fig2.add_trace(
    go.Scatter(
        x=[minimum, maximum],
        y=[minimum, maximum],
        mode="lines",
        name="완벽한 예측 기준선 | Ideal Prediction",
        line=dict(dash="dash")
    )
)

fig2.update_layout(
    hovermode="closest",
    template="plotly_white"
)

st.plotly_chart(fig2, use_container_width=True)

# ---------------------------
# 8. 결과 해석
# ---------------------------
st.header("6. 분석 결과 해석 | Interpretation")

st.write(
    "**R-squared (결정계수):** 회귀 모델이 측정값의 변동을 "
    "얼마나 설명하는지 나타냅니다."
)

st.write(
    "**RMSE (평균제곱근오차):** 실제 측정값과 예측값의 "
    "차이를 나타냅니다. 값이 작을수록 예측 오차가 작습니다."
)

st.write(
    "**그래프 해석:** 농도가 증가할수록 부상 시간이 길어지는지 "
    "물질별로 비교할 수 있습니다."
)

st.warning(
    "부상 시간은 효소 활성을 나타내는 간접 지표입니다. "
    "부상 시간이 길어졌다고 해서 직접적인 효소 저해가 "
    "확정되는 것은 아닙니다."
)

st.caption(
    "본 분석의 예시 데이터는 실제 실험값이 아니며, "
    "실제 탐구 결과를 얻으려면 측정 데이터로 교체해야 합니다."
)
