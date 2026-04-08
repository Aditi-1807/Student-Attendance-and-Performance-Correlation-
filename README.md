# 🎓 AI-Based Student Attendance & Performance Correlation
## ML Subject Mini Project

---

## 📌 Project Overview
This project uses **Machine Learning** to analyze and predict student academic performance
based on key factors like **Attendance**, **Study Hours**, **Previous Scores**, and more.

---

## 🗂️ Dataset
- **File:** `StudentPerformanceFactors.csv`
- **Rows:** 6607 students
- **Features:** 20 (Attendance, Hours Studied, Sleep Hours, Tutoring Sessions, etc.)
- **Target:** `Exam_Score` → converted to 3 classes: **High / Medium / Low**

---

## 🤖 ML Model Used
### Random Forest Classifier
- An ensemble of 100 decision trees
- Easy to understand: each tree votes, majority wins
- Provides **Feature Importance** scores
- Robust to outliers and missing data

---

## 📊 4 Plots Generated

| Plot | File | Description |
|------|------|-------------|
| 1 | `plot1_attendance_vs_score.png` | Scatter: Attendance % vs Exam Score |
| 2 | `plot2_feature_importance.png` | Bar: Which features matter most? |
| 3 | `plot3_confusion_matrix.png` | Heatmap: Model prediction accuracy |
| 4 | `plot4_attendance_distribution.png` | Histogram: Attendance by performance group |

---

## 🚀 How to Run

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn

# Run the project
python student_performance_ml.py
```

---

## 📁 File Structure
```
ML_Project/
│
├── student_performance_ml.py         ← Main ML script
├── StudentPerformanceFactors.csv     ← Dataset
├── plot1_attendance_vs_score.png     ← Plot 1
├── plot2_feature_importance.png      ← Plot 2
├── plot3_confusion_matrix.png        ← Plot 3
├── plot4_attendance_distribution.png ← Plot 4
└── README.md                         ← This file
```

---

## 🧠 Key Findings
- Students with **>80% attendance** consistently score higher
- **Previous Scores** and **Hours Studied** are the top predictors
- **Tutoring Sessions** and **Motivation Level** also contribute significantly

---

## 👨‍💻 Tech Stack
- Python 3.x
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
