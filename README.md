# 🎓 Student Dropout Early Warning System

## 🎯 Project Overview

This project is a **machine learning system** designed to predict student **dropout risk early in the semester**, helping academic advisors take timely actions. It analyzes **student engagement, academic performance, and demographics** to generate actionable risk assessments.

---

## 📊 Dataset

* **Source**: xAPI-Edu-Data (Kaggle)
* **Total Students**: 480
* **Features**: 17 variables including engagement, demographics, and academic performance
* **Target**: Academic performance class (L=Low/Dropout Risk, M=Medium, H=High)

**Key Features:**

* **Engagement**: raisedhands, VisITedResources, AnnouncementsView, Discussion
* **Demographics**: gender, NationalITy, PlaceofBirth, GradeID, StageID
* **Parental Factors**: ParentAnsweringSurvey, ParentschoolSatisfaction
* **Behavioral**: StudentAbsenceDays, Semester, Topic

---

## 🔧 Data Cleaning & Feature Preparation

* **Missing Values**: Checked and none found
* **Categorical Encoding**: Gender, stage, section, etc. one-hot encoded
* **Feature Scaling**: Numerical features normalized (StandardScaler)
* **Class Balance**: Dropout risk was 32%; stratified sampling used

**Feature Engineering Highlights:**

* **Engagement Score**: Overall participation
* **Active Participation**: Hands raised + discussions
* **Resource Utilization**: Visited resources + announcements
* **Parent Involvement**: Survey + satisfaction
* **Grade Level**: Numeric conversion
* **Absence Risk**: 7+ days absent → high risk

---

## 🤖 Model Development

### Models Tested:

* Logistic Regression
* Random Forest
* Gradient Boosting

| Model               | Accuracy  | AUC       | Precision | Recall | F1-Score |
| ------------------- | --------- | --------- | --------- | ------ | -------- |
| Logistic Regression | **66.7%** | **0.472** | 42.9%     | 9.7%   | 15.8%    |
| Random Forest       | 65.6%     | 0.432     | 37.5%     | 6.5%   | 11.1%    |
| Gradient Boosting   | 56.2%     | 0.394     | 28.6%     | 3.2%   | 5.8%     |

**Selected Model**: Logistic Regression

* Easy to explain and interpret
* Best overall AUC

---

### Risk Thresholds

* **High Risk 🔴**: ≥70% probability → immediate action
* **Medium Risk 🟡**: 30–70% → monitor & support
* **Low Risk 🟢**: <30% → normal progress

**Why these thresholds?**

* High risk → minimize false alarms
* Medium → proactive intervention
* Low → students safe, low concern

---

## 📈 Model Performance

* **Accuracy**: 66.7%
* **Precision**: 42.9%
* **Recall**: 9.7%
* **Specificity**: 93.8%
* **F1-Score**: 15.8%

**Confusion Matrix:**

```
                Predicted
                No Dropout   Dropout
Actual No Dropout     61         4
Actual Dropout        28         3
```

**Insights:**

* High specificity → low-risk students correctly identified
* Low recall → some dropout students missed
* False positives less costly than false negatives

---

## 🔍 Key Risk Factors

**High Risk Students Usually:**

* Low engagement (<25)
* Rarely use learning resources
* Poor parent involvement
* High absence (>7 days)
* Lower grade levels (G-01 to G-06)

**Protective Factors:**

* Active engagement
* Strong parent support
* Regular attendance
* Higher grade levels (G-09 to G-12)

---

## 📋 Deliverables

* **Code & Model**: `train_model_simple.py`, `dropout_prediction_model.joblib`
* **Predictions**: `student_predictions.csv` (risk scores & labels)
* **Notebook**: `student_dropout_prediction.ipynb`
* **Streamlit App**: `app.py` → interactive dashboard for advisors
* **Feature Importance**: `feature_importance.csv`

---

## 🚀 How to Run

```bash
# Install required packages
pip install pandas numpy scikit-learn matplotlib seaborn joblib streamlit plotly

# Run Streamlit app
streamlit run app.py
```

**Folder Structure:**

```
student-dropout-system/
├── app.py
├── train_model_simple.py
├── student_dropout_prediction.ipynb
├── dropout_prediction_model.joblib
├── student_predictions.csv
├── xAPI-Edu-Data.csv
├── feature_importance.csv
└── README.md
```

---

## 💡 How Advisors Can Use This

* **Daily**: Check high-risk students
* **Weekly**: Plan interventions for medium/high risk students
* **Documentation**: Track actions & outcomes
* **Collaboration**: Coordinate with support staff

**Intervention Strategy:**

* High Risk → urgent meeting & support plan
* Medium Risk → monitor & provide academic resources
* Low Risk → regular guidance

---

## 🔬 Technical Details

* **Pipeline**: ColumnTransformer (numerical + categorical) + Logistic Regression
* **Features**: Raw + engineered engagement, parent involvement, grade, absence
* **Output**: Risk score (0–1), risk label (Low/Medium/High), binary prediction

---

## 📊 Limitations & Ethics

* Small dataset → model limited
* Single semester, specific region
* Fairness & transparency considered
* Human oversight required for final decisions

---

## 🔄 Future Improvements

* More semesters & schools
* Socioeconomic & learning difficulty features
* Track risk over time
* Ensemble models for better accuracy
* Real-time LMS integration & automated alerts

