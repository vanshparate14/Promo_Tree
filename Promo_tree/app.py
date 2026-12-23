from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.preprocessing import LabelEncoder
import json

app = Flask(__name__)
CORS(app)

# ─── In-memory training data store ───────────────────────────────────────────
training_data = []

# ─── Feature engineering helpers ─────────────────────────────────────────────
def encode_features(record):
    """Convert a raw input dict into a numeric feature vector."""
    dept_map = {
        "engineering": 0, "sales": 1, "marketing": 2,
        "hr": 3, "finance": 4, "operations": 5
    }
    edu_map = {"high school": 0, "bachelor": 1, "master": 2, "phd": 3}
    perf_map = {"poor": 0, "average": 1, "good": 2, "excellent": 3}
    bool_map = {"yes": 1, "no": 0, True: 1, False: 0}

    return [
        float(record["years_experience"]),
        float(record["performance_score"]),          # 1-10
        perf_map.get(str(record["performance_rating"]).lower(), 1),
        float(record["projects_completed"]),
        float(record["training_hours"]),
        float(record["attendance_rate"]),             # 0-100
        bool_map.get(record["team_lead_experience"], 0),
        float(record["salary_hike_percent"]),
        edu_map.get(str(record["education_level"]).lower(), 1),
        dept_map.get(str(record["department"]).lower(), 0),
        float(record["certifications"]),
        bool_map.get(record["kpi_met"], 1),
    ]

FEATURE_NAMES = [
    "Years Experience", "Performance Score", "Performance Rating",
    "Projects Completed", "Training Hours", "Attendance Rate",
    "Team Lead Experience", "Salary Hike %", "Education Level",
    "Department", "Certifications", "KPIs Met"
]

# ─── Build / retrain the model ────────────────────────────────────────────────
def build_model():
    if len(training_data) < 5:
        return None, None
    X = np.array([encode_features(r) for r in training_data])
    y = np.array([1 if r["promoted"] else 0 for r in training_data])
    clf = DecisionTreeClassifier(max_depth=5, random_state=42)
    clf.fit(X, y)
    return clf, export_text(clf, feature_names=FEATURE_NAMES)

# ─── Seed with realistic default data ────────────────────────────────────────
def seed_data():
    base = [
        # promoted = True
        dict(years_experience=7, performance_score=9, performance_rating="excellent",
             projects_completed=15, training_hours=80, attendance_rate=96,
             team_lead_experience="yes", salary_hike_percent=18, education_level="master",
             department="engineering", certifications=3, kpi_met="yes", promoted=True),
        dict(years_experience=5, performance_score=8, performance_rating="good",
             projects_completed=10, training_hours=60, attendance_rate=92,
             team_lead_experience="yes", salary_hike_percent=15, education_level="bachelor",
             department="sales", certifications=2, kpi_met="yes", promoted=True),
        dict(years_experience=8, performance_score=9, performance_rating="excellent",
             projects_completed=20, training_hours=100, attendance_rate=98,
             team_lead_experience="yes", salary_hike_percent=20, education_level="phd",
             department="finance", certifications=4, kpi_met="yes", promoted=True),
        dict(years_experience=6, performance_score=8, performance_rating="good",
             projects_completed=12, training_hours=70, attendance_rate=94,
             team_lead_experience="no", salary_hike_percent=14, education_level="master",
             department="marketing", certifications=2, kpi_met="yes", promoted=True),
        dict(years_experience=10, performance_score=9, performance_rating="excellent",
             projects_completed=25, training_hours=90, attendance_rate=97,
             team_lead_experience="yes", salary_hike_percent=22, education_level="master",
             department="engineering", certifications=5, kpi_met="yes", promoted=True),
        # promoted = False
        dict(years_experience=2, performance_score=5, performance_rating="average",
             projects_completed=4, training_hours=20, attendance_rate=80,
             team_lead_experience="no", salary_hike_percent=5, education_level="bachelor",
             department="hr", certifications=0, kpi_met="no", promoted=False),
        dict(years_experience=1, performance_score=4, performance_rating="poor",
             projects_completed=2, training_hours=10, attendance_rate=75,
             team_lead_experience="no", salary_hike_percent=3, education_level="high school",
             department="operations", certifications=0, kpi_met="no", promoted=False),
        dict(years_experience=3, performance_score=6, performance_rating="average",
             projects_completed=5, training_hours=30, attendance_rate=85,
             team_lead_experience="no", salary_hike_percent=7, education_level="bachelor",
             department="sales", certifications=1, kpi_met="no", promoted=False),
        dict(years_experience=2, performance_score=5, performance_rating="average",
             projects_completed=3, training_hours=25, attendance_rate=82,
             team_lead_experience="no", salary_hike_percent=6, education_level="bachelor",
             department="marketing", certifications=0, kpi_met="yes", promoted=False),
        dict(years_experience=4, performance_score=6, performance_rating="average",
             projects_completed=7, training_hours=40, attendance_rate=88,
             team_lead_experience="no", salary_hike_percent=9, education_level="bachelor",
             department="finance", certifications=1, kpi_met="no", promoted=False),
    ]
    training_data.extend(base)

seed_data()

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    clf, tree_text = build_model()
    if clf is None:
        return jsonify({"error": "Not enough training data (need ≥ 5 records)."}), 400

    try:
        features = encode_features(data)
    except Exception as e:
        return jsonify({"error": f"Feature encoding failed: {str(e)}"}), 400

    X = np.array([features])
    prediction = clf.predict(X)[0]
    proba = clf.predict_proba(X)[0]

    # Rule-based explanation from decision path
    node_indicator = clf.decision_path(X)
    leaf_id = clf.apply(X)
    node_ids = node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]

    rules = []
    tree_ = clf.tree_
    for node_id in node_ids:
        if leaf_id[0] == node_id:
            break
        feat = FEATURE_NAMES[tree_.feature[node_id]]
        threshold = tree_.threshold[node_id]
        direction = "≤" if features[tree_.feature[node_id]] <= threshold else ">"
        rules.append(f"{feat} {direction} {threshold:.2f}")

    return jsonify({
        "promoted": bool(prediction),
        "confidence": round(float(max(proba)) * 100, 1),
        "promote_probability": round(float(proba[1]) * 100, 1),
        "no_promote_probability": round(float(proba[0]) * 100, 1),
        "decision_rules": rules,
        "tree_text": tree_text,
        "training_samples": len(training_data)
    })


@app.route("/train", methods=["POST"])
def train():
    """Accept a labelled record and add it to training data."""
    data = request.get_json()
    required = ["years_experience", "performance_score", "performance_rating",
                "projects_completed", "training_hours", "attendance_rate",
                "team_lead_experience", "salary_hike_percent", "education_level",
                "department", "certifications", "kpi_met", "promoted"]
    for field in required:
        if field not in data:
            return jsonify({"error": f"Missing field: {field}"}), 400

    training_data.append(data)
    clf, _ = build_model()
    return jsonify({
        "message": "Record added. Model retrained.",
        "total_samples": len(training_data),
        "model_ready": clf is not None
    })


@app.route("/stats", methods=["GET"])
def stats():
    promoted_count = sum(1 for r in training_data if r["promoted"])
    not_promoted = len(training_data) - promoted_count
    clf, tree_text = build_model()
    return jsonify({
        "total_samples": len(training_data),
        "promoted": promoted_count,
        "not_promoted": not_promoted,
        "model_ready": clf is not None,
        "tree_structure": tree_text if tree_text else "Need ≥ 5 samples"
    })


@app.route("/clear", methods=["POST"])
def clear():
    training_data.clear()
    seed_data()
    return jsonify({"message": "Data reset to defaults.", "total_samples": len(training_data)})


if __name__ == "__main__":
    print("🌳 Decision Tree Promotion System — Backend Running")
    print("   API  : http://localhost:5000")
    app.run(debug=True, port=5000)
