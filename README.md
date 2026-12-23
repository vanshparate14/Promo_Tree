# 🌳 PromoTree — Decision Tree Promotion System

A transparent AI promotion decision tool using Decision Trees.

---

## 📁 Project Structure
```
promotion_system/
├── app.py            ← Flask backend (Decision Tree API)
├── index.html        ← Frontend UI
├── requirements.txt  ← Python dependencies
└── README.md
```

---

## ⚙️ Setup & Run (VS Code)

### Step 1 — Install Python dependencies
Open the terminal in VS Code (`Ctrl + ~`) and run:
```bash
pip install -r requirements.txt
```

### Step 2 — Start the Backend
```bash
python app.py
```
You should see:
```
🌳 Decision Tree Promotion System — Backend Running
   API  : http://localhost:5000
```

### Step 3 — Open the Frontend
Open `index.html` in your browser:
- Right-click `index.html` → **Open with Live Server** (if you have the VS Code Live Server extension), OR
- Simply double-click `index.html` to open it in your default browser.

---

## 🚀 How to Use

### 🔍 Predict Tab
Fill in all 12 employee attributes and click **Run Decision Tree**. The system will:
- Show **Promoted / Not Promoted** verdict
- Display the **confidence %**
- Show the **exact decision path** (which conditions led to the decision)
- Display the **full tree structure** in text

### 🧪 Train Tab
Add your own labelled employee records to improve the model. The tree retrains automatically after each addition.

### 📊 Insights Tab
View dataset statistics and the full trained tree structure.

---

## 🧠 AI Technique Details

| Item | Detail |
|---|---|
| **Algorithm** | Decision Tree Classifier (scikit-learn) |
| **Max Depth** | 5 levels |
| **Features** | 12 employee attributes |
| **Output** | Binary: Promoted / Not Promoted |
| **Explainability** | Decision path shown for every prediction |

### Features Used
1. Years of Experience
2. Performance Score (1–10)
3. Performance Rating (Poor/Average/Good/Excellent)
4. Projects Completed
5. Training Hours
6. Attendance Rate (%)
7. Team Lead Experience (Yes/No)
8. Salary Hike (%)
9. Education Level
10. Department
11. Certifications
12. KPIs Met (Yes/No)

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/predict` | Predict promotion for an employee |
| POST | `/train` | Add a labelled record & retrain |
| GET | `/stats` | Get dataset stats + tree structure |
| POST | `/clear` | Reset data to defaults |
