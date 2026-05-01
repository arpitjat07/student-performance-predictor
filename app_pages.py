"""Pages module for the Student Performance Predictor app."""
import streamlit as st
import pandas as pd
import numpy as np
import os
from PIL import Image
from sklearn.linear_model import LogisticRegression


def _fix_model_compat(model):
    """Patch models pickled with older sklearn versions."""
    if isinstance(model, LogisticRegression) and not hasattr(model, "multi_class"):
        model.multi_class = "auto"
    return model


def preprocess_input(input_df, feature_columns, label_encoders, scaler):
    """Shared preprocessing for single and batch prediction."""
    missing_cols = [c for c in feature_columns if c not in input_df.columns]
    for c in missing_cols:
        input_df[c] = 0
    input_df = input_df[feature_columns]

    yes_no_cols = ["part_time_job", "upcoming_deadline"]
    for col in yes_no_cols:
        if col in input_df.columns:
            input_df[col] = input_df[col].astype(str).str.strip().str.lower().map(
                {"yes": 1, "no": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}
            ).fillna(0).astype(int)

    for col, le in label_encoders.items():
        if col in input_df.columns:
            def safe_transform(val):
                try:
                    return le.transform([val])[0]
                except (ValueError, KeyError):
                    return le.transform([le.classes_[0]])[0]
            input_df[col] = input_df[col].astype(str).apply(safe_transform)

    return scaler.transform(input_df)


def page_home(metadata):
    st.markdown("<h1>Overview</h1>", unsafe_allow_html=True)
    st.markdown('<p class="subtitle">High-level summary of the predictive model and its underlying methodology.</p>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    cards = [
        ("Model Name", metadata.get("model_name", "N/A")),
        ("Accuracy", f'{metadata.get("accuracy", 0):.1%}'),
        ("F1 Score", f'{metadata.get("f1_score", 0):.3f}'),
        ("Dataset Size", f'{metadata.get("dataset_rows", 0):,}'),
    ]
    for col, (label, value) in zip([col1, col2, col3, col4], cards):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

    st.markdown("<h2>Methodology</h2>", unsafe_allow_html=True)
    steps = [
        ("1", "Data Collection", "Student demographics, study patterns, and lifestyle factors are securely aggregated."),
        ("2", "Model Training", "Machine learning algorithms process historical records to identify success indicators."),
        ("3", "Prediction", "The deployed model estimates academic outcomes based on current student data."),
    ]
    hcols = st.columns(3)
    for col, (num, title, desc) in zip(hcols, steps):
        with col:
            st.markdown(f'<div class="method-card"><div class="method-circle">{num}</div><div><div class="method-title">{title}</div><div class="method-desc">{desc}</div></div></div>', unsafe_allow_html=True)

    st.markdown("<h2>Model Comparison</h2>", unsafe_allow_html=True)
    if "all_model_results" in metadata:
        comp_df = pd.DataFrame.from_dict(metadata["all_model_results"], orient="index")
        comp_df = comp_df.reset_index().rename(columns={"index": "Model", "accuracy": "Accuracy", "f1_score": "F1 Score"})
        comp_df["Accuracy"] = comp_df["Accuracy"].apply(lambda x: f"{x:.2%}")
        comp_df["F1 Score"] = comp_df["F1 Score"].apply(lambda x: f"{x:.3f}")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)


def page_analysis():
    st.markdown("<h1>Analysis</h1>", unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Exploratory data analysis and model evaluation</p>', unsafe_allow_html=True)
    plots_dir = "plots"
    if not os.path.exists(plots_dir):
        st.info("No plots directory found.")
        return
    all_plots = sorted([f for f in os.listdir(plots_dir) if f.endswith(".png")])
    cm_plots = [p for p in all_plots if "confusion_matrix" in p]
    other_plots = [p for p in all_plots if "confusion_matrix" not in p]

    if other_plots:
        st.markdown("<h2>Data Distributions</h2>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        for i, plot_name in enumerate(other_plots):
            caption = plot_name.replace(".png", "").replace("_", " ").title()
            with (col1 if i % 2 == 0 else col2):
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.image(Image.open(os.path.join(plots_dir, plot_name)), use_container_width=True)
                st.markdown(f'<div class="plot-caption">{caption}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

    if cm_plots:
        st.markdown("<h2>Model Evaluation</h2>", unsafe_allow_html=True)
        cm_cols = st.columns(3)
        for i, plot_name in enumerate(cm_plots):
            caption = plot_name.replace(".png", "").replace("_", " ").title()
            with cm_cols[i % 3]:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.image(Image.open(os.path.join(plots_dir, plot_name)), use_container_width=True)
                st.markdown(f'<div class="plot-caption">{caption}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)


def _render_result(pred_class, prob, metadata):
    """Render prediction result cards and recommendations."""
    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown("<h2>Prediction Result</h2>", unsafe_allow_html=True)
    res_col1, res_col2 = st.columns([1, 2])
    confidence = max(prob) * 100
    with res_col1:
        cls = "pass" if pred_class == "Pass" else "fail"
        st.markdown(f'<div class="card result-card-{cls}"><div class="result-text-{cls}">{pred_class.upper()}</div><div class="confidence-text">Confidence: {confidence:.1f}%</div></div>', unsafe_allow_html=True)
    with res_col2:
        fail_p, pass_p = prob[0] * 100, prob[1] * 100
        st.markdown(f'''<div class="card">
            <div class="prob-label"><span>Fail</span><span>{fail_p:.1f}%</span></div>
            <div class="prob-bar-bg"><div class="prob-bar-fill-fail" style="width:{fail_p}%"></div></div>
            <div class="prob-label" style="margin-top:12px"><span>Pass</span><span>{pass_p:.1f}%</span></div>
            <div class="prob-bar-bg" style="margin-bottom:0"><div class="prob-bar-fill-pass" style="width:{pass_p}%"></div></div>
        </div>''', unsafe_allow_html=True)

    st.markdown("<h2>Recommendations</h2>", unsafe_allow_html=True)
    if pred_class == "Fail":
        st.markdown('<p>Based on the predictive profile, the student is at risk. Consider the following interventions:</p><p>Increase structured study hours. Reviewing materials regularly can significantly impact retention and performance.</p><p>Optimize sleep schedule. A consistent 7-8 hours of sleep per night is critical for cognitive function and focus.</p><p>Manage screen time. Limit non-academic digital engagement to reduce cognitive load and prevent burnout.</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p>Based on the predictive profile, the student is on track for success. Consider the following:</p><p>Maintain consistent academic habits. The current balance of study and rest is effective.</p><p>Explore advanced topics. Engagement in extracurricular academic projects can further enhance foundational skills.</p><p>Mentorship opportunities. Sharing knowledge with peers can reinforce understanding and develop leadership capabilities.</p>', unsafe_allow_html=True)


def page_predict(active_model, feature_columns, label_encoders, scaler, metadata, model_display_name):
    st.markdown("<h1>Predict</h1>", unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Enter student information to predict exam outcome</p>', unsafe_allow_html=True)
    st.markdown(f'<div class="card" style="border-left:3px solid #4f8ff7;padding:12px 20px;margin-bottom:24px"><span style="color:#8b949e">Using model:</span> <span style="color:#f0f2f5;font-weight:600">{model_display_name}</span></div>', unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        with st.form("prediction_form", border=False):
            st.markdown('<h3 style="margin-top:0;border-top:none;padding-top:0">Demographics</h3>', unsafe_allow_html=True)
            d1, d2, d3 = st.columns(3)
            with d1: age = st.slider("Age", 16, 25, 20)
            with d2:
                g_opts = label_encoders["gender"].classes_ if "gender" in label_encoders else ["Male", "Female", "Other"]
                gender = st.selectbox("Gender", g_opts)
            with d3:
                a_opts = label_encoders["academic_level"].classes_ if "academic_level" in label_encoders else ["High School", "Undergraduate", "Postgraduate"]
                academic_level = st.selectbox("Academic Level", a_opts)

            st.markdown("<h3>Academic Activity</h3>", unsafe_allow_html=True)
            s1, s2, s3 = st.columns(3)
            with s1:
                study_hours = st.number_input("Study Hours", 0.0, 24.0, 5.0)
                social_media_hours = st.number_input("Social Media Hours", 0.0, 24.0, 2.0)
            with s2:
                self_study_hours = st.number_input("Self Study Hours", 0.0, 24.0, 2.0)
                gaming_hours = st.number_input("Gaming Hours", 0.0, 24.0, 1.0)
            with s3:
                online_classes_hours = st.number_input("Online Classes Hours", 0.0, 24.0, 3.0)
                screen_time_hours = st.number_input("Total Screen Time Hours", 0.0, 24.0, 6.0)

            st.markdown("<h3>Health and Lifestyle</h3>", unsafe_allow_html=True)
            h1, h2, h3 = st.columns(3)
            with h1:
                sleep_hours = st.number_input("Sleep Hours", 0.0, 24.0, 7.0)
                mental_health_score = st.number_input("Mental Health Score", 0, 100, 70)
                productivity_score = st.number_input("Productivity Score", 0, 100, 75)
            with h2:
                exercise_minutes = st.number_input("Exercise Minutes", 0, 300, 30)
                focus_index = st.number_input("Focus Index", 0, 100, 70)
            with h3:
                caffeine_intake_mg = st.number_input("Caffeine Intake (mg)", 0, 1000, 100)
                burnout_level = st.number_input("Burnout Level", 0, 100, 30)

            st.markdown("<h3>Other Factors</h3>", unsafe_allow_html=True)
            o1, o2, o3 = st.columns(3)
            with o1: part_time_job = st.selectbox("Part-time Job", ["No", "Yes"])
            with o2: upcoming_deadline = st.selectbox("Upcoming Deadline", ["No", "Yes"])
            with o3:
                iq_opts = label_encoders["internet_quality"].classes_ if "internet_quality" in label_encoders else ["Poor", "Average", "Good"]
                internet_quality = st.selectbox("Internet Quality", iq_opts)
            st.markdown("<br/>", unsafe_allow_html=True)
            submit_btn = st.form_submit_button("Run Prediction", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    if submit_btn:
        input_dict = dict(age=age, gender=gender, academic_level=academic_level,
            study_hours=study_hours, self_study_hours=self_study_hours,
            online_classes_hours=online_classes_hours, social_media_hours=social_media_hours,
            gaming_hours=gaming_hours, sleep_hours=sleep_hours, screen_time_hours=screen_time_hours,
            exercise_minutes=exercise_minutes, caffeine_intake_mg=caffeine_intake_mg,
            part_time_job=part_time_job, upcoming_deadline=upcoming_deadline,
            internet_quality=internet_quality, mental_health_score=mental_health_score,
            focus_index=focus_index, burnout_level=burnout_level, productivity_score=productivity_score)
        input_df = pd.DataFrame([input_dict])
        input_scaled = preprocess_input(input_df, feature_columns, label_encoders, scaler)
        _fix_model_compat(active_model)
        pred = active_model.predict(input_scaled)[0]
        prob = active_model.predict_proba(input_scaled)[0]
        classes = metadata.get("performance_classes", ["Fail", "Pass"])
        pred_class = pred if isinstance(pred, str) else classes[pred]
        _render_result(pred_class, prob, metadata)


RAW_COLUMNS = ["age", "gender", "academic_level", "study_hours", "self_study_hours",
    "online_classes_hours", "social_media_hours", "gaming_hours", "sleep_hours",
    "screen_time_hours", "exercise_minutes", "caffeine_intake_mg", "part_time_job",
    "upcoming_deadline", "internet_quality", "mental_health_score", "focus_index",
    "burnout_level", "productivity_score"]


def page_batch_predict(active_model, feature_columns, label_encoders, scaler, metadata, model_display_name):
    st.markdown("<h1>Batch Predict</h1>", unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Upload a CSV of student records for bulk prediction</p>', unsafe_allow_html=True)
    st.markdown(f'<div class="card" style="border-left:3px solid #4f8ff7;padding:12px 20px;margin-bottom:24px"><span style="color:#8b949e">Using model:</span> <span style="color:#f0f2f5;font-weight:600">{model_display_name}</span></div>', unsafe_allow_html=True)

    # Template download
    template_csv = ",".join(RAW_COLUMNS) + "\n"
    st.download_button("Download CSV Template", data=template_csv.encode(), file_name="student_template.csv", mime="text/csv")

    uploaded = st.file_uploader("Upload filled CSV", type=["csv"], help="Upload the template CSV with student data filled in.")

    if uploaded is not None:
        try:
            upload_df = pd.read_csv(uploaded)
        except Exception:
            st.error("Invalid file format. Please use the provided template.")
            return

        missing = [c for c in RAW_COLUMNS if c not in upload_df.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
            return

        st.markdown(f'<p style="color:#8b949e">{len(upload_df)} students loaded</p>', unsafe_allow_html=True)
        st.dataframe(upload_df.head(), use_container_width=True, hide_index=True)

        if st.button("Run Batch Prediction", use_container_width=True):
            proc_df = upload_df[RAW_COLUMNS].copy()
            input_scaled = preprocess_input(proc_df, feature_columns, label_encoders, scaler)
            _fix_model_compat(active_model)
            preds = active_model.predict(input_scaled)
            probs = active_model.predict_proba(input_scaled)

            classes = metadata.get("performance_classes", ["Fail", "Pass"])
            result_df = upload_df.copy()
            result_df["prediction"] = [p if isinstance(p, str) else classes[p] for p in preds]
            result_df["pass_probability"] = np.round(probs[:, 1], 2)
            result_df["fail_probability"] = np.round(probs[:, 0], 2)
            result_df["model_used"] = model_display_name

            st.markdown("<h2>Results</h2>", unsafe_allow_html=True)
            st.dataframe(result_df, use_container_width=True, hide_index=True)

            total = len(result_df)
            pass_count = (result_df["prediction"] == "Pass").sum()
            fail_count = total - pass_count
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Total Students</div><div class="metric-value">{total}</div></div>', unsafe_allow_html=True)
            with mc2:
                st.markdown(f'<div class="metric-card" style="border-left-color:#22c55e"><div class="metric-label">Pass</div><div class="metric-value">{pass_count} ({pass_count/total:.0%})</div></div>', unsafe_allow_html=True)
            with mc3:
                st.markdown(f'<div class="metric-card" style="border-left-color:#ef4444"><div class="metric-label">Fail</div><div class="metric-value">{fail_count} ({fail_count/total:.0%})</div></div>', unsafe_allow_html=True)

            csv_bytes = result_df.to_csv(index=False).encode()
            st.download_button("Download Results CSV", data=csv_bytes, file_name="predictions_result.csv", mime="text/csv")


def page_feature_guide():
    st.markdown("<h1>Feature Guide</h1>", unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Understanding each input feature and how to assess it.</p>', unsafe_allow_html=True)

    def _feature(name, desc, range_str=None, how=None):
        html = f'<div style="padding:12px 0;border-bottom:1px solid #2d3139">'
        html += f'<div style="font-weight:600;color:#f0f2f5;margin-bottom:4px">{name}</div>'
        html += f'<div style="color:#c9d1d9;margin-bottom:4px">{desc}</div>'
        if range_str:
            html += f'<div style="margin-bottom:4px"><span style="background:#1a1d23;border:1px solid #2d3139;border-radius:4px;padding:2px 8px;font-size:12px;color:#8b949e">Range: {range_str}</span></div>'
        if how:
            html += f'<div style="font-style:italic;color:#8b949e;font-size:13px">{how}</div>'
        html += '</div>'
        st.markdown(html, unsafe_allow_html=True)

    with st.expander("Demographics", expanded=True):
        _feature("age", "Your current age in years.", "16 - 25", "Use your actual age.")
        _feature("gender", "Your gender identity. Options: Male, Female, Other.")
        _feature("academic_level", "Your current level of education. Options: High School, Undergraduate, Postgraduate.")

    with st.expander("Study and Screen Time"):
        _feature("study_hours", "Average hours spent studying per day, including classes, homework, and revision.", "0 - 10 hours", "Track your study time for a typical week and divide by 7. Include lectures, tutorials, and homework.")
        _feature("self_study_hours", "Hours spent studying independently outside of scheduled classes.", "0 - 6 hours", "Count time spent reading, practicing problems, or reviewing notes on your own.")
        _feature("online_classes_hours", "Hours spent attending online classes or watching recorded lectures per day.", "0 - 5 hours")
        _feature("social_media_hours", "Hours spent on social media platforms per day (Instagram, Twitter, TikTok, etc.).", "0 - 8 hours", "Check your phone's screen time report under the social media category.")
        _feature("gaming_hours", "Hours spent playing video games per day.", "0 - 6 hours")
        _feature("screen_time_hours", "Total screen time per day across all devices, including study, entertainment, and social media.", "1 - 14 hours", "Check Settings > Screen Time on your phone, plus estimate laptop usage.")

    with st.expander("Health and Lifestyle"):
        _feature("sleep_hours", "Average hours of sleep per night.", "4 - 10 hours")
        _feature("exercise_minutes", "Total minutes of physical exercise per day (walking, gym, sports, yoga).", "0 - 150 minutes")
        _feature("caffeine_intake_mg", "Daily caffeine consumption in milligrams.", "0 - 500 mg", "A cup of coffee is approximately 95 mg, a cup of tea is 47 mg, an energy drink is 80-150 mg.")
        _feature("mental_health_score", "Self-rated mental health on a scale of 1 to 10. Considers stress, anxiety, mood, and emotional well-being.", "1 (very poor) - 10 (excellent)", "Rate how you have felt over the past week. 1 = constant stress/anxiety, 5 = average with some stress, 10 = calm, happy, and in control.")
        _feature("focus_index", "Self-assessed ability to concentrate during study sessions, scored from 1 to 60.", "1 - 60", "Consider how long you can study without distraction. Under 15 = very low focus. 15-30 = moderate. 30-45 = good focus. 45-60 = deep focus for extended periods.")
        _feature("burnout_level", "Self-assessed level of academic burnout, scored from 1 to 100.", "1 - 100", "Consider fatigue, lack of motivation, and feeling overwhelmed. Under 20 = fresh and motivated. 20-50 = some tiredness. 50-75 = significant fatigue. 75-100 = severely burned out.")
        _feature("productivity_score", "Self-assessed daily productivity, scored from 1 to 100.", "1 - 100", "At the end of a typical day, rate how much of your planned work you completed. Under 25 = very little done. 25-50 = about half. 50-75 = most tasks done. 75-100 = highly productive day.")

    with st.expander("Other Factors"):
        _feature("part_time_job", "Whether you currently hold a part-time job. Options: Yes / No.")
        _feature("upcoming_deadline", "Whether you have an assignment or exam deadline approaching within the next 7 days. Options: Yes / No.")
        _feature("internet_quality", "Quality of your internet connection for online learning. Options: Poor, Average, Good.", None, "Poor = frequent disconnections or buffering. Average = mostly stable but occasional issues. Good = fast and reliable.")
