import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_regression

from sklearn.model_selection import train_test_split

from sklearn.ensemble import AdaBoostRegressor

from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="AdaBoost Regression",
    page_icon="📈",
    layout="wide"
)

# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

h1, h2, h3 {
    color: #00F5FF;
}

.stButton>button {
    background-color: #00F5FF;
    color: black;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# TITLE
# =====================================

st.title("📈 Synthetic Regression Dataset ")

st.markdown("---")

# =====================================
# GENERATE DATASET
# =====================================

X, y = make_regression(
    n_samples=1000,
    n_features=6,
    noise=10,
    random_state=42
)

features = [
    'Feature_1',
    'Feature_2',
    'Feature_3',
    'Feature_4',
    'Feature_5',
    'Feature_6'
]

df = pd.DataFrame(X, columns=features)

df['Target'] = y

# =====================================
# DATA PREVIEW
# =====================================

st.subheader("📊 Dataset Preview")

st.dataframe(df.head())

# =====================================
# DATASET SHAPE
# =====================================

st.subheader("📐 Dataset Shape")

st.write(df.shape)

# =====================================
# VISUALIZATION
# =====================================

st.subheader("📈 Data Visualization")

col1, col2 = st.columns(2)

# -------- SCATTER --------

with col1:

    fig1, ax1 = plt.subplots(figsize=(4,3))

    ax1.scatter(
        df['Feature_1'],
        df['Target'],
        alpha=0.6
    )

    ax1.set_title("Feature 1 vs Target")

    st.pyplot(fig1)

# -------- BOXPLOT --------

with col2:

    fig2, ax2 = plt.subplots(figsize=(4,3))

    ax2.boxplot(df['Target'])

    ax2.set_title("Target Boxplot")

    st.pyplot(fig2)

# =====================================
# HEATMAP
# =====================================

st.subheader("🔥 Correlation Heatmap")

fig_heat, ax_heat = plt.subplots(figsize=(8,6))

sns.heatmap(
    df.corr(),
    cmap='coolwarm',
    annot=True,
    ax=ax_heat
)

ax_heat.set_title("Correlation Heatmap")

st.pyplot(fig_heat)

# =====================================
# FEATURES & TARGET
# =====================================

X = df.drop('Target', axis=1)

y = df['Target']

# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================
# BASE ESTIMATOR
# =====================================

base_model = DecisionTreeRegressor(
    max_depth=6
)

# =====================================
# ADABOOST REGRESSOR
# =====================================

model = AdaBoostRegressor(
    estimator=base_model,
    n_estimators=300,
    learning_rate=0.1,
    random_state=42
)

# =====================================
# TRAIN MODEL
# =====================================

model.fit(X_train, y_train)

# =====================================
# PREDICTIONS
# =====================================

y_pred = model.predict(X_test)

# =====================================
# METRICS
# =====================================

r2 = r2_score(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

# =====================================
# MODEL PERFORMANCE
# =====================================

st.subheader("📊 Model Performance")

m1, m2, m3 = st.columns(3)

with m1:

    st.metric(
        "R² Score",
        round(r2, 4)
    )

with m2:

    st.metric(
        "MSE",
        round(mse, 4)
    )

with m3:

    st.metric(
        "MAE",
        round(mae, 4)
    )

# =====================================
# MODEL PARAMETERS
# =====================================

st.subheader("⚙️ Model Parameters")

st.write({
    "n_estimators": 300,
    "learning_rate": 0.1,
    "base_estimator": "DecisionTreeRegressor(max_depth=6)"
})

# =====================================
# ACTUAL VS PREDICTED
# =====================================

st.subheader("📉 Actual vs Predicted")

fig3, ax3 = plt.subplots(figsize=(5,4))

ax3.scatter(
    y_test,
    y_pred,
    alpha=0.6
)

ax3.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r'
)

ax3.set_xlabel("Actual Values")

ax3.set_ylabel("Predicted Values")

ax3.set_title("Prediction Performance")

st.pyplot(fig3)

# =====================================
# FEATURE IMPORTANCE
# =====================================

st.subheader("⭐ Feature Importance")

importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

fig4, ax4 = plt.subplots(figsize=(7,5))

ax4.barh(
    importance['Feature'],
    importance['Importance']
)

ax4.set_xlabel("Importance")

ax4.set_ylabel("Feature")

ax4.set_title("Feature Importance")

ax4.invert_yaxis()

st.pyplot(fig4)

# =====================================
# USER INPUT SECTION
# =====================================

st.markdown("---")

st.subheader("📈 Predict Target Value")

input_values = []

c1, c2 = st.columns(2)

for idx, feature in enumerate(features):

    min_val = float(df[feature].min())

    max_val = float(df[feature].max())

    mean_val = float(df[feature].mean())

    with c1 if idx % 2 == 0 else c2:

        value = st.slider(
            feature,
            min_val,
            max_val,
            mean_val
        )

    input_values.append(value)

# =====================================
# INPUT DATAFRAME
# =====================================

input_df = pd.DataFrame(
    [input_values],
    columns=features
)

# =====================================
# PREDICTION
# =====================================

prediction = model.predict(input_df)

# =====================================
# BUTTON
# =====================================

if st.button("Predict"):

    st.success(
        f"📈 Predicted Value: {prediction[0]:.2f}"
    )

# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.info("Synthetic Regression Dataset + AdaBoost Regression + Streamlit")