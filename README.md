# Online Course Completion Time Predictor

## Domain
**EdTech (Education Technology)** — Platforms like Coursera, Udemy, edX, Byju's, Unacademy

## Problem Statement
Predict how many **weeks** a student will take to complete an online course based on their study behavior and performance.

> "Given student details, predict course completion time."

## Dataset
**Source:** [Kaggle — Student Course Completion Prediction Dataset](https://www.kaggle.com/datasets/nisargpatel344/student-course-completion-prediction-dataset)
- **100,000** student records
- **40** features covering demographics, study behavior, quiz scores, course details, and more

## Machine Learning Type
**Regression** — The output is a continuous number (weeks), not categories.

## Input Features (Independent Variables)

| Feature | Description | Example |
|---------|-------------|---------|
| Daily Study Hours | Hours studied per day (derived from session frequency × duration) | 1.0, 3.5, 6.0 |
| Module Difficulty | Course difficulty level | 1=Beginner, 2=Intermediate, 3=Advanced |
| Quiz Score Average | Student's average quiz performance (%) | 55%, 75%, 90% |
| Learning Pace | How fast the student learns | 1=Slow, 2=Medium, 3=Fast |
| Video Completion Rate | Percentage of videos watched | 40%, 65%, 85% |
| Progress Percentage | Current course progress | 30%, 55%, 80% |
| Course Duration (Days) | Total planned course length | 30, 45, 60, 90 |
| Assignments Submitted | Number of assignments completed | 0–10 |
| Discussion Participation | Forum activity score | 0–12 |
| Internet Quality | Connection quality | 1=Low, 2=Medium, 3=High |

## Output (Dependent Variable)
**Estimated Completion Time (in weeks)** — e.g., 4 weeks, 6 weeks, 10 weeks

## Models Used
1. **Linear Regression** — Baseline model
2. **Random Forest Regressor** — Ensemble tree-based model
3. **Gradient Boosting Regressor** — Boosted tree-based model

## Project Structure

```
Predictor/
├── data/
│   └── Course_Completion_Prediction.csv   # Kaggle dataset
├── models/
│   ├── best_model.pkl                     # Saved best model
│   ├── scaler.pkl                         # Feature scaler
│   └── model_metadata.pkl                 # Model info
├── outputs/
│   ├── eda_plots.png                      # EDA visualizations
│   ├── model_comparison.png               # Actual vs Predicted plots
│   ├── feature_importance.png             # Feature importance chart
│   └── residual_plot.png                  # Residual analysis
├── course_completion_predictor.py         # Main training pipeline
├── predict.py                             # Interactive prediction script
├── requirements.txt                       # Python dependencies
└── README.md                              # This file
```

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python course_completion_predictor.py
```
This will:
- Load and preprocess the dataset
- Generate EDA visualizations
- Train 3 regression models
- Compare and evaluate models
- Save the best model to `models/`
- Show a prediction demo

### 3. Make Predictions (Interactive)
```bash
python predict.py
```
Enter student details when prompted and get predicted completion time.

## How the System Works

1. **Collect Data** — Load 100K student records from Kaggle
2. **Feature Engineering** — Create target variable (completion weeks), encode categories
3. **EDA** — Visualize distributions, correlations, patterns
4. **Split Dataset** — 80% training, 20% testing
5. **Train Models** — Linear Regression, Random Forest, Gradient Boosting
6. **Evaluate** — Compare MAE, RMSE, R² scores
7. **Predict** — Input new student details → get estimated weeks

## Evaluation Metrics

| Metric | Meaning |
|--------|---------|
| MAE | Average error in weeks |
| RMSE | Root mean squared error (penalizes large errors) |
| R² Score | How well the model explains variance (1.0 = perfect) |

## Real-World Applications

- **Personalized course schedules** for students
- **Identify slow learners** early for intervention
- **Improve completion rates** through targeted support
- **Better learning analytics** for education platforms

## Tech Stack
- Python 3.x
- pandas, numpy — Data processing
- scikit-learn — Machine learning
- matplotlib, seaborn — Visualization
- joblib — Model serialization
