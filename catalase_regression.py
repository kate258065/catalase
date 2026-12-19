
# 카탈레이스 효소 활성 변화 회귀 분석
# 소금물, 황산아연 7수화물, 비타민 C 비교

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

# 1. 물질별 분자량 (g/mol)
molecular_weights = {
    "소금물": 58.44,             # NaCl
    "황산아연 7수화물": 287.54,   # ZnSO4·7H2O
    "비타민 C": 176.12            # C6H8O6
}

# 2. 실험 데이터 불러오기
data = pd.read_csv("experiment_data.csv")

# 필수 열 확인
required_columns = [
    "compound",
    "concentration_percent",
    "rise_time_seconds",
    "replicate"
]

for col in required_columns:
    if col not in data.columns:
        raise ValueError(f"CSV 파일에 '{col}' 열이 없습니다.")

# 숫자 데이터 변환
data["concentration_percent"] = pd.to_numeric(
    data["concentration_percent"], errors="raise"
)

data["rise_time_seconds"] = pd.to_numeric(
    data["rise_time_seconds"], errors="raise"
)

# 3. 데이터 오류 확인
if (data["rise_time_seconds"] <= 0).any():
    raise ValueError("부상 시간은 0보다 커야 합니다.")

if data["concentration_percent"].isna().any():
    raise ValueError("농도에 빈칸이 있습니다.")

# 4. 질량 퍼센트 농도를 몰농도(mM)로 변환
# 2.5%는 100mL 용액에 2.5g이 녹아 있다는 의미(w/v)로 가정
def convert_to_mM(row):
    compound = row["compound"]
    percent = row["concentration_percent"]

    if compound == "물(대조군)":
        return 0

    if compound not in molecular_weights:
        raise ValueError(f"등록되지 않은 물질: {compound}")

    molecular_weight = molecular_weights[compound]

    # g/100mL -> g/L -> mol/L -> mmol/L
    molarity = (percent * 10 / molecular_weight) * 1000

    return molarity

data["molarity_mM"] = data.apply(convert_to_mM, axis=1)

# 5. 물질별 평균 부상 시간 출력
summary = data.groupby(
    ["compound", "concentration_percent"]
)["rise_time_seconds"].agg(
    ["mean", "std", "count"]
).reset_index()

print("\n[물질별 평균 부상 시간]")
print(summary.to_string(index=False))

# 6. 회귀 분석
# 물질 종류와 몰농도, 두 변수의 상호작용을 분석
model = smf.ols(
    formula="rise_time_seconds ~ molarity_mM * C(compound)",
    data=data
).fit()

print("\n[회귀 분석 결과]")
print(model.summary())

# 7. 물질별 농도-부상 시간 그래프
plt.figure(figsize=(10, 6))

for compound in data["compound"].unique():
    subset = data[data["compound"] == compound]

    grouped = subset.groupby(
        "concentration_percent"
    )["rise_time_seconds"].mean()

    plt.plot(
        grouped.index,
        grouped.values,
        marker="o",
        label=compound
    )

plt.xlabel("Concentration (%)")
plt.ylabel("Mean rise time (seconds)")
plt.title("Catalase Activity: Paper Disk Rise Time")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("concentration_comparison.png", dpi=300)
plt.show()

# 8. 실제 측정값과 회귀 예측값 비교
data["predicted_time"] = model.predict(data)

plt.figure(figsize=(7, 6))
plt.scatter(
    data["rise_time_seconds"],
    data["predicted_time"]
)

minimum = min(
    data["rise_time_seconds"].min(),
    data["predicted_time"].min()
)
maximum = max(
    data["rise_time_seconds"].max(),
    data["predicted_time"].max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Measured rise time (seconds)")
plt.ylabel("Predicted rise time (seconds)")
plt.title("Measured vs Predicted Values")
plt.grid(True)
plt.tight_layout()
plt.savefig("regression_result.png", dpi=300)
plt.show()

# 9. 분석 지표 출력
print("\n[모델 성능]")
print("R-squared:", round(model.rsquared, 4))
print("Adjusted R-squared:", round(model.rsquared_adj, 4))
print("RMSE:", round(np.sqrt(model.mse_resid), 4))

print("\n분석이 완료되었습니다.")
