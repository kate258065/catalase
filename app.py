
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

st.set_page_config(
    page_title="카탈레이스 효소 활성 분석",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 카탈레이스 효소 활성 회귀 분석")
st.write(
    "소금물, 황산아연 7수화물, 비타민 C의 "
    "농도에 따른 카탈레이스 반응 시간을 분석합니다."
)

st.info(
    "실험에서 측정한 거름종이 부상 시간을 입력하세요. "
    "부상 시간은 효소 활성을 나타내는 간접 지표입니다."
)

st.subheader("1. 실험 데이터 업로드")

st.write(
    "CSV 파일에는 compound, concentration_percent, "
    "rise_time_seconds, replicate 열이 필요합니다."
)

template = pd.DataFrame({
    "compound": ["물(대조군)", "소금물", "황산아연 7수화물", "비타민 C"],
    "concentration_percent": [0, 2.5, 2.5, 2.5],
    "rise_time_seconds": [10, 12, 15, 11],
    "replicate": [1, 1, 1, 1]
})

st.download_button(
    "CSV 입력 양식 다운로드",
    template.to_csv(index=False).encode("utf-8-sig"),
    "experiment_template.csv",
    "text/csv"
)

uploaded_file = st.file_uploader(
    "실험 데이터 CSV 파일 선택",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        required = [
            "compound",
            "concentration_percent",
            "rise_time_seconds",
            "replicate"
        ]

        if not all(col in df.columns for col in required):
            st.error("CSV 파일의 열 이름을 확인하세요.")
            st.stop()

        df = df[required].copy()

        df["concentration_percent"] = pd.to_numeric(
            df["concentration_percent"], errors="coerce"
        )
        df["rise_time_seconds"] = pd.to_numeric(
            df["rise_time_seconds"], errors="coerce"
        )

        if df.isnull().any().any():
            st.error("빈칸 또는 숫자가 아닌 데이터가 있습니다.")
            st.stop()

        if (df["rise_time_seconds"] <= 0).any():
            st.error("부상 시간은 0보다 커야 합니다.")
            st.stop()

        if (df["concentration_percent"] < 0).any():
            st.error("농도는 음수가 될 수 없습니다.")
            st.stop()

        weights = {
            "소금물": 58.44,
            "황산아연 7수화물": 287.54,
            "비타민 C": 176.12,
            "물(대조군)": None
        }

        unknown = set(df["compound"]) - set(weights)

        if unknown:
            st.error(f"등록되지 않은 물질: {unknown}")
            st.stop()

        if (df["compound"] == "물(대조군)").any():
            if (
                df.loc[
                    df["compound"] == "물(대조군)",
                    "concentration_percent"
                ] != 0
            ).any():
                st.error("대조군 농도는 0이어야 합니다.")
                st.stop()

        def to_mM(row):
            compound = row["compound"]
            percent = row["concentration_percent"]

            if compound == "물(대조군)":
                return 0

            return percent * 10 / weights[compound] * 1000

        df["molarity_mM"] = df.apply(to_mM, axis=1)

        st.subheader("2. 입력한 실험 데이터")
        st.dataframe(df, use_container_width=True)

        st.subheader("3. 물질별 평균 부상 시간")

        summary = df.groupby(
            ["compound", "concentration_percent"]
        )["rise_time_seconds"].agg(
            ["mean", "std", "count"]
        ).reset_index()

        st.dataframe(summary, use_container_width=True)

        st.subheader("4. 농도별 부상 시간 비교")

        fig, ax = plt.subplots(figsize=(9, 5))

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
        ax.set_title("Concentration and Catalase Reaction Time")
        ax.legend()
        ax.grid(True)

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("5. 회귀 분석")

        if df["compound"].nunique() < 2:
            st.warning("회귀 분석을 위해 두 종류 이상의 물질이 필요합니다.")

        elif df["molarity_mM"].nunique() < 2:
            st.warning("서로 다른 농도의 데이터가 필요합니다.")

        else:
            model = smf.ols(
                "rise_time_seconds ~ C(compound) * molarity_mM",
                data=df
            ).fit()

            st.write("**회귀 분석 결과**")
            st.text(model.summary().as_text())

            col1, col2 = st.columns(2)

            col1.metric(
                "R-squared",
                f"{model.rsquared:.4f}"
            )

            col2.metric(
                "RMSE",
                f"{np.sqrt(model.mse_resid):.4f}"
            )

            st.subheader("6. 결과 해석")

            st.write(
                "R-squared는 모델이 측정값의 변동을 "
                "얼마나 설명하는지 나타냅니다."
            )

            st.write(
                "같은 물질 안에서 농도가 증가할 때 "
                "부상 시간이 증가하는지 그래프를 통해 확인하세요."
            )

            st.warning(
                "이 회귀 모델은 관찰된 실험값을 설명하는 모델입니다. "
                "부상 시간 증가만으로 직접적인 효소 저해를 "
                "확정할 수 없습니다. 또한 적은 수의 물질로 "
                "일반적인 화학적 특성의 효과를 확정할 수 없습니다."
            )

    except Exception as e:
        st.error(f"데이터 처리 중 오류가 발생했습니다: {e}")

else:
    st.info("먼저 실험 데이터 CSV 파일을 업로드하세요.")
