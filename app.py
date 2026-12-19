
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr

st.header("용액별 실제값과 예측값 비교")
st.subheader("Actual vs Predicted Comparison by Solution")

solution_names = {
    "소금물 (Salt Water)": "소금물 | Salt Water",
    "황산아연 7수화물 (Zinc Sulfate Heptahydrate)": "황산아연 7수화물 | Zinc Sulfate Heptahydrate",
    "비타민 C (Vitamin C)": "비타민 C | Vitamin C"
}

# 데이터 확인
required_columns = [
    "compound",
    "concentration_percent",
    "rise_time_seconds"
]

if not all(col in df.columns for col in required_columns):
    st.error("데이터 열 이름을 확인해 주세요.")
    st.stop()

# 용액별 분석 반복문
for compound, title in solution_names.items():

    st.markdown(f"### {title}")

    part = df[df["compound"] == compound].copy()

    if part.empty:
        st.warning(f"{title}: 해당 용액의 데이터가 없습니다.")
        continue

    # 농도별 평균 계산
    grouped = (
        part.groupby("concentration_percent")
        ["rise_time_seconds"]
        .mean()
        .reset_index()
        .sort_values("concentration_percent")
    )

    X = grouped[["concentration_percent"]].to_numpy()
    y = grouped["rise_time_seconds"].to_numpy()

    if len(grouped) < 3:
        st.warning("농도 데이터가 3개 미만이라 분석할 수 없습니다.")
        continue

    # LOOCV 교차검증
    loo = LeaveOneOut()
    predicted = np.zeros(len(y))

    for train_index, test_index in loo.split(X):
        model = LinearRegression()
        model.fit(X[train_index], y[train_index])
        predicted[test_index] = model.predict(X[test_index])

    # 평가 지표
    correlation = pearsonr(y, predicted).statistic
    mse = mean_squared_error(y, predicted)
    mae = mean_absolute_error(y, predicted)
    r2 = r2_score(y, predicted)

    # 실제값과 예측값 그래프
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=grouped["concentration_percent"],
        y=y,
        mode="lines+markers",
        name="실제값 | Actual",
        marker=dict(size=10),
        hovertemplate=
        "농도: %{x}%<br>실제값: %{y:.2f}초<extra></extra>"
    ))

    fig.add_trace(go.Scatter(
        x=grouped["concentration_percent"],
        y=predicted,
        mode="lines+markers",
        name="예측값 | Predicted",
        marker=dict(size=10, symbol="diamond"),
        line=dict(dash="dash"),
        hovertemplate=
        "농도: %{x}%<br>예측값: %{y:.2f}초<extra></extra>"
    ))

    fig.update_layout(
        title=f"{title} - 실제값과 예측값 비교",
        xaxis_title="농도 (%) | Concentration (%)",
        yaxis_title="부상 시간 (초) | Rise Time (s)",
        template="plotly_white",
        hovermode="x unified",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    # 지표 출력
    st.markdown("#### 예측 성능 평가 | Prediction Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("상관계수 | r", f"{correlation:.4f}")
    col2.metric("MSE", f"{mse:.4f}")
    col3.metric("MAE", f"{mae:.4f}")
    col4.metric("R²", f"{r2:.4f}")

    # 결과표
    result = pd.DataFrame({
        "농도 (%)": grouped["concentration_percent"].values,
        "실제값 (초)": y,
        "예측값 (초)": predicted,
        "오차 (초)": y - predicted
    })

    with st.expander("상세 분석 결과 보기"):
        st.dataframe(result.round(4), use_container_width=True)

    st.caption(
        "농도별 평균값을 이용한 LOOCV 결과입니다. "
        "농도 수준이 적으므로 참고용으로 해석해야 합니다."
    )

    st.divider()
