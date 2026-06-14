import streamlit as st
import pandas    as pd
import numpy     as np
import joblib
import os
from sklearn.preprocessing import LabelEncoder

# ══════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════
st.set_page_config(
    page_title = "Employee Retention Predictor",
    page_icon  = "🧠",
    layout     = "wide",
)

# ══════════════════════════════════════════════════════════
# LOAD ARTIFACT
# ══════════════════════════════════════════════════════════
MODEL_PATH = "model_artifacts/employee_retention_model.pkl"

@st.cache_resource
def load_artifact():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found at `{MODEL_PATH}`. "
                 "Run the notebook first to generate it.")
        st.stop()
    return joblib.load(MODEL_PATH)

artifact     = load_artifact()
model        = artifact["model"]
model_name   = artifact["model_name"]
scaler       = artifact["scaler"]
feature_cols = artifact["feature_cols"]
ordinal_maps = artifact["ordinal_maps"]
metrics      = artifact["metrics"]

# ══════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════
st.title("🧠 Employee Retention Predictor")
st.markdown(
    "Predict whether a Data Scientist is **likely to seek a job change** "
    "based on their profile. Fill in the details below and click **Predict**."
)

col_info1, col_info2, col_info3, col_info4 = st.columns(4)
col_info1.metric("Model",    model_name)
col_info2.metric("ROC-AUC",  f"{metrics['ROC-AUC']:.4f}")
col_info3.metric("F1-Score", f"{metrics['F1-Score']:.4f}")
col_info4.metric("Accuracy", f"{metrics['Accuracy']:.4f}")

st.divider()

# ══════════════════════════════════════════════════════════
# SIDEBAR — BULK CSV UPLOAD
# ══════════════════════════════════════════════════════════
with st.sidebar:
    st.header("📂 Batch Prediction")
    st.markdown("Upload a CSV with the same columns as `data.csv` for bulk predictions.")
    uploaded = st.file_uploader("Upload CSV", type="csv")
    st.markdown("---")
    st.markdown("**Required columns:**")
    st.code(
        "city, city_development_index, gender,\n"
        "relevent_experience, enrolled_university,\n"
        "education_level, major_discipline,\n"
        "experience, company_size, company_type,\n"
        "last_new_job, training_hours"
    )

# ══════════════════════════════════════════════════════════
# PREPROCESSING FUNCTION  (mirrors the notebook exactly)
# ══════════════════════════════════════════════════════════
def preprocess(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()

    # Drop id if present
    df.drop(columns=["enrollee_id"], errors="ignore", inplace=True)

    # ── Missing values ────────────────────────────────────
    for col in ["company_size", "company_type"]:
        df[col] = df[col].fillna("Unknown")

    df["major_discipline"] = (
        df.groupby("education_level", group_keys=False)["major_discipline"]
          .transform(lambda x: x.fillna(
              x.mode()[0] if not x.mode().empty else "No Major"
          ))
    )
    for col in ["gender", "enrolled_university", "education_level",
                "experience", "last_new_job"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    # ── Ordinal encoding ──────────────────────────────────
    for col, mapping in ordinal_maps.items():
        if col in df.columns:
            fallbacks = {"experience": 10, "last_new_job": 1,
                         "education_level": 2, "company_size": 0}
            df[col] = df[col].map(mapping).fillna(fallbacks.get(col, 0))

    # ── Nominal encoding ──────────────────────────────────
    nominal_cols = ["city", "gender", "relevent_experience",
                    "enrolled_university", "major_discipline", "company_type"]
    le = LabelEncoder()
    for col in nominal_cols:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    # ── Feature engineering ───────────────────────────────
    df["is_high_cdi_city"]  = (df["city_development_index"] >= 0.9).astype(int)
    df["cdi_x_experience"]  = df["city_development_index"] * df["experience"]
    df["log_training_hours"]= np.log1p(df["training_hours"])
    df["low_exp_flag"]      = (df["experience"] <= 2).astype(int)
    df["is_enrolled"]       = (df.get("enrolled_university", 0) != 0).astype(int)

    df.drop(columns=["training_hours"], errors="ignore", inplace=True)

    # ── Align to training feature order ───────────────────
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_cols]

    # ── Scale numerical features ──────────────────────────
    scale_cols = ["city_development_index", "log_training_hours",
                  "cdi_x_experience", "experience", "last_new_job"]
    scale_cols = [c for c in scale_cols if c in df.columns]
    df[scale_cols] = scaler.transform(df[scale_cols])

    return df

# ══════════════════════════════════════════════════════════
# SINGLE PREDICTION FORM
# ══════════════════════════════════════════════════════════
st.subheader("👤 Single Employee Prediction")

with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        city                = st.selectbox("City Code",
            options=["city_103","city_40","city_21","city_115","city_162",
                     "city_176","city_160","city_46","city_61","city_114",
                     "city_13","city_159","city_102","city_67","city_100",
                     "city_16","city_71","city_104","city_64","city_101",
                     "Other"],
            index=0)
        cdi                 = st.slider("City Development Index", 0.45, 0.95, 0.75, 0.01)
        gender              = st.selectbox("Gender", ["Male","Female","Other"])
        relevent_experience = st.selectbox("Relevant Experience",
                                           ["Has relevent experience",
                                            "No relevent experience"])

    with c2:
        enrolled_university = st.selectbox("Enrolled in University",
                                           ["no_enrollment",
                                            "Full time course",
                                            "Part time course"])
        education_level     = st.selectbox("Education Level",
                                           ["Graduate","Masters","Phd",
                                            "High School","Primary School"])
        major_discipline    = st.selectbox("Major Discipline",
                                           ["STEM","Humanities","Other",
                                            "Business Degree","Arts","No Major"])
        experience          = st.selectbox("Years of Experience",
                                           ["<1"] + [str(i) for i in range(1,21)] + [">20"],
                                           index=5)

    with c3:
        company_size        = st.selectbox("Company Size",
                                           ["Unknown","<10","10/49","50-99",
                                            "100-500","500-999","1000-4999",
                                            "5000-9999","10000+"])
        company_type        = st.selectbox("Company Type",
                                           ["Pvt Ltd","Funded Startup",
                                            "Public Sector","Early Stage Startup",
                                            "NGO","Other","Unknown"])
        last_new_job        = st.selectbox("Years Since Last Job Change",
                                           ["never","1","2","3","4",">4"])
        training_hours      = st.number_input("Training Hours", 1, 336, 50)

    submitted = st.form_submit_button("🔍 Predict", use_container_width=True)

if submitted:
    input_dict = {
        "city"               : city,
        "city_development_index": cdi,
        "gender"             : gender,
        "relevent_experience": relevent_experience,
        "enrolled_university": enrolled_university,
        "education_level"    : education_level,
        "major_discipline"   : major_discipline,
        "experience"         : experience,
        "company_size"       : company_size,
        "company_type"       : company_type,
        "last_new_job"       : last_new_job,
        "training_hours"     : training_hours,
    }
    input_df   = pd.DataFrame([input_dict])
    processed  = preprocess(input_df)
    prediction = model.predict(processed)[0]
    proba      = model.predict_proba(processed)[0]

    st.divider()
    res_col1, res_col2 = st.columns([1, 2])

    with res_col1:
        if prediction == 1:
            st.error("## 🚨 Likely to Seek Job Change")
        else:
            st.success("## ✅ Likely to Stay")

    with res_col2:
        st.markdown("**Prediction Confidence**")
        col_a, col_b = st.columns(2)
        col_a.metric("Probability of Staying",      f"{proba[0]*100:.1f}%")
        col_b.metric("Probability of Seeking Job",  f"{proba[1]*100:.1f}%")

        st.progress(float(proba[1]), text=f"Job-seeking risk: {proba[1]*100:.1f}%")

    with st.expander("🔬 View processed feature values"):
        st.dataframe(processed.T.rename(columns={0: "Value"}), use_container_width=True)

# ══════════════════════════════════════════════════════════
# BATCH PREDICTION (CSV upload)
# ══════════════════════════════════════════════════════════
if uploaded is not None:
    st.divider()
    st.subheader("📊 Batch Prediction Results")

    raw_batch  = pd.read_csv(uploaded)
    st.markdown(f"Uploaded **{len(raw_batch):,} rows**. Processing...")

    proc_batch = preprocess(raw_batch)
    preds      = model.predict(proc_batch)
    probas     = model.predict_proba(proc_batch)[:, 1]

    raw_batch["Prediction"]         = preds
    raw_batch["Prediction Label"]   = raw_batch["Prediction"].map(
        {0: "✅ Stay", 1: "🚨 Seeking Job"})
    raw_batch["Job-Seeking Risk %"] = (probas * 100).round(2)

    # Summary metrics
    s1, s2, s3 = st.columns(3)
    s1.metric("Total Employees",   f"{len(raw_batch):,}")
    s2.metric("Likely to Stay",    f"{(preds==0).sum():,}")
    s3.metric("Likely to Leave",   f"{(preds==1).sum():,}")

    st.dataframe(
        raw_batch[["Prediction Label","Job-Seeking Risk %"] +
                  [c for c in raw_batch.columns
                   if c not in ["Prediction","Prediction Label","Job-Seeking Risk %"]]
                 ].sort_values("Job-Seeking Risk %", ascending=False),
        use_container_width=True,
    )

    csv_out = raw_batch.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Results CSV", csv_out,
                       "retention_predictions.csv", "text/csv")

# ══════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════
st.divider()
st.caption(
    f"Model: **{model_name}**  |  "
    f"AUC: {metrics['ROC-AUC']:.4f}  |  "
    f"F1: {metrics['F1-Score']:.4f}  |  "
    "Employee Retention Predictor — Data Science Project"
)
