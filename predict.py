"""
===============================================================================
Predict Course Completion Time — Interactive Script
===============================================================================
Run this script after training the model (course_completion_predictor.py).
It loads the saved model and lets you enter student details to get predictions.
===============================================================================
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd


def load_model():
    """Load the saved model, scaler, and metadata."""
    base_dir = os.path.dirname(__file__)
    model_dir = os.path.join(base_dir, "models")

    model_path = os.path.join(model_dir, "best_model.pkl")
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    meta_path = os.path.join(model_dir, "model_metadata.pkl")

    if not os.path.exists(model_path):
        print("ERROR: No trained model found!")
        print("Please run 'course_completion_predictor.py' first to train the model.")
        sys.exit(1)

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    metadata = joblib.load(meta_path)

    return model, scaler, metadata


def get_user_input():
    """Get student details interactively from the user."""
    print("\n" + "=" * 50)
    print("  ENTER STUDENT DETAILS")
    print("=" * 50)

    daily_study_hours = float(input("\n  Daily Study Hours (0.5 - 10.0): "))

    print("  Module Difficulty:")
    print("    1 = Beginner (Easy)")
    print("    2 = Intermediate (Medium)")
    print("    3 = Advanced (Hard)")
    difficulty = int(input("  Enter choice (1/2/3): "))

    quiz_score = float(input("\n  Quiz Score Average (0 - 100): "))

    print("\n  Learning Pace:")
    print("    1 = Slow")
    print("    2 = Medium")
    print("    3 = Fast")
    pace = int(input("  Enter choice (1/2/3): "))

    video_rate = float(input("\n  Video Completion Rate % (0 - 100): "))
    progress = float(input("  Current Progress % (0 - 100): "))
    course_days = int(input("  Course Duration (days, e.g., 30/45/60/90): "))
    assignments = int(input("  Assignments Submitted (0 - 10): "))
    discussions = int(input("  Discussion Participation (0 - 12): "))

    print("\n  Internet Connection Quality:")
    print("    1 = Low")
    print("    2 = Medium")
    print("    3 = High")
    internet = int(input("  Enter choice (1/2/3): "))

    return pd.DataFrame([{
        "Daily_Study_Hours": daily_study_hours,
        "Module_Difficulty": difficulty,
        "Quiz_Score_Avg": quiz_score,
        "Learning_Pace_Num": pace,
        "Video_Completion_Rate": video_rate,
        "Progress_Percentage": progress,
        "Course_Duration_Days": course_days,
        "Assignments_Submitted": assignments,
        "Discussion_Participation": discussions,
        "Internet_Quality_Num": internet,
    }])


def predict_completion(model, scaler, metadata, student_data):
    """Predict completion time for given student data."""
    if metadata["uses_scaler"]:
        student_scaled = scaler.transform(student_data)
        prediction = model.predict(student_scaled)[0]
    else:
        prediction = model.predict(student_data)[0]

    return max(1.0, min(52.0, round(prediction, 1)))


def main():
    print("=" * 50)
    print("  ONLINE COURSE COMPLETION TIME PREDICTOR")
    print("=" * 50)

    model, scaler, metadata = load_model()
    print(f"\n  Model loaded: {metadata['model_name']}")
    print(f"  Model R² Score: {metadata['r2_score']:.4f}")

    while True:
        student_data = get_user_input()
        weeks = predict_completion(model, scaler, metadata, student_data)

        print("\n" + "─" * 50)
        print(f"  ★ PREDICTED COMPLETION TIME: {weeks} weeks")
        print(f"    (approximately {weeks * 7:.0f} days)")
        print("─" * 50)

        again = input("\n  Predict for another student? (y/n): ").strip().lower()
        if again != "y":
            print("\n  Thank you! Goodbye.\n")
            break


if __name__ == "__main__":
    main()
