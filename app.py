
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

st.set_page_config(
    page_title="카탈레이스 회귀 분석",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 카탈레이스 효소 활성 회귀 분석")
st.write("물질의 종류와 농도에 따른 효소 반응 시간 분석")

st.warning(
    "현재 표시되는 값은 프로그램 작동 확인을 위한 가상 데이터입니다. "
    "실제 실험 결과가 아닙니다."
)

# 1. 가상 실험 데이터
# 실제 측정값을 얻으면 아래 시간을 교체해야 함
data = []

compounds = {
    "소금물": [10, 11, 12, 13],
    "황산아연 7수화물": [12, 14, 16, 18],
    "비타민 C": [11, 12, 13, 14]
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

# 2. 물질별 분자량
weights = {
    "소금물": 58.44,
    "황산아연 7수화물": 287.54,
    "비타민 C": 176.12
}

# 3. 농도를 몰농도로 변환
def convert_to_mM(row):
    return (
        row["concentration_percent"] * 10
        / weights[row["compound"]] * 1000
    )

df["molarity_mM"] = df.apply(convert_to_mM, axis=1)

# 4. 제목 및 데이터
st.subheader("1. 분석 데이터")
st.dataframe(df, use_container_width=True)

# 5. 평균값
summary = df.groupby(
    ["compound", "concentration_percent"]
)["rise_time_seconds"].agg(
    ["mean", "std"]
).reset_index()

st.subheader("2. 물질별 평균 부상 시간")
st.dataframe(summary, use_container_width=True)

# 6. 농도별 그래프
st.subheader("3. 농도에 따른 부상 시간 변화")

fig, ax = plt.subplots(figsize=(10, 5))

for compound in df["compound"].unique():
    part = df[df["compound"] == compound]

    means = part.groupby(
        "concentration_percent"
    )["rise_time_seconds"].mean()

    ax.plot(
        means.index,
        means.values,
        marker="o",
        label=compound
    )

ax.set_xlabel("Concentration (%)")
ax.set_ylabel("Mean rise time (seconds)")
ax.set_title("Catalase Reaction Time")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# 7. 회귀 분석
st.subheader("4. 회귀 분석 결과")

model = smf.ols(
    "rise_time_seconds ~ C(compound) * molarity_mM",
    data=df
).fit()

col1, col2 = st.columns(2)

col1.metric(
    "R-squared",
    f"{model.rsquared:.4f}"
)

col2.metric(
    "RMSE",
    f"{np.sqrt(model.mse_resid):.4f}"
)

st.text(model.summary().as_text())

# 8. 예측값과 실제값 비교
st.subheader("5. 측정값과 회귀 예측값 비교")

df["predicted"] = model.predict(df)

fig2, ax2 = plt.subplots(figsize=(7, 5))

ax2.scatter(
    df["rise_time_seconds"],
    df["predicted"]
)

ax2.set_xlabel("Measured time (seconds)")
ax2.set_ylabel("Predicted time (seconds)")
ax2.set_title("Measured vs Predicted")
ax2.grid(True)

st.pyplot(fig2)
plt.close(fig2)

# 9. 해석
st.subheader("6. 분석 해석")

st.write(
    "R-squared는 회귀 모델이 부상 시간의 변동을 "
    "얼마나 설명하는지를 나타냅니다."
)

st.write(
    "그래프에서 농도가 증가할 때 부상 시간이 길어지는 "
    "물질이 있는지 비교할 수 있습니다."
)

st.info(
    "부상 시간이 길어지는 것은 효소 반응이 느려졌을 가능성을 "
    "보여주는 간접 지표입니다. 직접적인 효소 저해라고 "
    "확정할 수는 없습니다."
)
