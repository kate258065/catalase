
# ==========================================
# 용액별 실제값 vs 예측값 비교 분석
# Actual vs Predicted Comparison
# ==========================================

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
    "황산아연 7수화물 (Zinc Sulfate Heptahydrate)":
        "황산아연 7수화물 | Zinc Sulfate Heptahydrate",
    "비타민 C (Vitamin C)": "비타민 C | Vitamin C"
}

for compound, title in solution_names.items():

    st.markdown(f"### {title}")

    # 해당 용액 데이터만 선택
    part = df[df["compound"] == compound].copy()

    # 농도별 평균값 계산
    grouped = (
        part.groupby("concentration_percent")
        ["rise_time_seconds"]
        .mean()
        .reset_index()
        .sort_values("concentration_percent")
    )

    X = grouped[["concentration_percent"]].values
    y = grouped["rise_time_seconds"].values

    if len(grouped) < 3:
        st.warning("예측 분석을 위한 농도 데이터가 부족합니다.")
        continue

    # ----------------------------------
    # Leave-One-Concentration-Out 교차검증
    # ----------------------------------

    loo = LeaveOneOut()
    predicted = np.zeros(len(y))

    for train_index, test_index in loo.split(X):

        X_train = X[train_index]
        X_test = X[test_index]

        y_train = y[train_index]

        model = LinearRegression()
        model.fit(X_train, y_train)

        predicted[test_index] = model.predict(X_test)

    # ----------------------------------
    # 평가 지표 계산
    # ----------------------------------

    correlation = pearsonr(y, predicted).statistic
    mse = mean_squared_error(y, predicted)
    mae = mean_absolute_error(y, predicted)
    r2 = r2_score(y, predicted)

    # ----------------------------------
    # 실제값과 예측값 비교 그래프
    # ----------------------------------

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=grouped["concentration_percent"],
        y=y,
        mode="lines+markers",
        name="실제값 | Actual",
        marker=dict(size=10),
        hovertemplate=
        "농도 | Concentration: %{x}%<br>" +
        "실제 부상 시간 | Actual: %{y:.2f}초" +
        "<extra></extra>"
    ))

    fig.add_trace(go.Scatter(
        x=grouped["concentration_percent"],
        y=predicted,
        mode="lines+markers",
        name="예측값 | Predicted",
        marker=dict(size=10, symbol="diamond"),
        line=dict(dash="dash"),
        hovertemplate=
        "농도 | Concentration: %{x}%<br>" +
        "예측 부상 시간 | Predicted: %{y:.2f}초" +
        "<extra></extra>"
    ))

    fig.update_layout(
        title=f"{title} - 실제값과 예측값 비교",
        xaxis_title="농도 (%) | Concentration (%)",
        yaxis_title="부상 시간 (초) | Rise Time (s)",
        template="plotly_white",
        hovermode="x unified",
        height=450,
        legend_title="데이터 종류 | Data Type"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------
    # 평가 지표 출력
    # ----------------------------------

    st.markdown("#### 예측 성능 평가 | Prediction Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("상관계수 | Correlation (r)", f"{correlation:.4f}")
    col2.metric("MSE", f"{mse:.4f}")
    col3.metric("MAE", f"{mae:.4f}")
    col4.metric("R²", f"{r2:.4f}")

    # ----------------------------------
    # 실제값과 예측값 표
    # ----------------------------------

    result = pd.DataFrame({
        "농도 (%) | Concentration (%)":
            grouped["concentration_percent"].values,
        "실제값 (초) | Actual (s)": y,
        "예측값 (초) | Predicted (s)": predicted,
        "오차 (초) | Error (s)": y - predicted
    })

    with st.expander("농도별 실제값 및 예측값 상세 확인"):
        st.dataframe(
            result.round(4),
            use_container_width=True
        )

    st.caption(
        "※ 평가는 농도별 평균값 4개를 이용한 LOOCV 결과입니다. "
        "농도 수준이 적으므로 지표를 일반적인 예측 성능으로 "
        "확정해서 해석하지 마세요."
    )

    st.divider()
