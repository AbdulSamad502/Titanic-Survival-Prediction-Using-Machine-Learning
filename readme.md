# Titanic Survival Prediction

## Project Overview
This project aims to predict the survival of passengers aboard the Titanic using machine learning. It utilizes the classic Kaggle Titanic dataset, performing data preprocessing, feature engineering, and model training with Logistic Regression. The final model can generate predictions suitable for Kaggle submission.

---

## Dataset
- **train.csv**: Training dataset containing passenger information and survival labels.
- **test.csv**: Test dataset for generating predictions.
- **titanic_submission.csv**: Generated submission file containing predictions for the test set.

Key features include:
- Passenger demographics: `Age`, `Sex`, `Fare`, `Pclass`
- Family features: `SibSp`, `Parch`, `FamilySize`, `IsAlone`
- Derived features: `Title`, `Deck`, `Age_bin`, `Fare_bin`
- Cabin and ticket information processed into meaningful features

---

## Steps / Workflow

1. **Data Loading & Cleaning**
   - Load datasets using Pandas.
   - Drop unnecessary columns like `PassengerId`, `Ticket`, and later `Cabin`/`Name`.
   - Handle missing values and fix inconsistent data (e.g., blood pressure swap if present).

2. **Feature Engineering**
   - Create family-related features (`FamilySize`, `IsAlone`).
   - Extract `Title` from passenger names and group rare titles.
   - Convert cabin numbers to `Deck`.
   - Bin numerical features like `Age` and `Fare`.
   - Interaction features like `Age * BMI` equivalents can be applied if needed.

3. **Train/Test Split**
   - Use `StratifiedShuffleSplit` to preserve the survival ratio in train/test sets.

4. **Pipeline & Preprocessing**
   - Numerical features: Imputed with median and standardized.
   - Categorical features: Imputed with most frequent value and one-hot encoded.
   - Full preprocessing via `ColumnTransformer`.

5. **Model Training**
   - Train a `LogisticRegression` model on the processed training set.
   - Evaluate with cross-validation and local test accuracy.

6. **Evaluation**
   - Metrics include accuracy, cross-validation score, and feature importance ranking.

7. **Kaggle Submission**
   - Preprocess test set.
   - Generate survival predictions.
   - Save as `titanic_submission.csv` for submission.

---

## Dependencies
- Python 3.x
- Pandas
- Numpy
- Scikit-learn
- Matplotlib

Install dependencies with:

```bash
pip install pandas numpy scikit-learn matplotlib

Usage

# Clone the repository:

git clone https://github.com/AbdulSamad502/Titanic-Survival-Prediction.git
cd Titanic-Survival-Prediction

Place train.csv and test.csv in the project directory.

# Run the script:

python main.py
The submission file titanic_submission.csv will be generated in the project folder.

# Results & Insights

Logistic Regression achieves high accuracy for survival prediction.
Feature importance highlights key predictors like Sex, Title, Fare, Pclass, and Age_bin.
Engineered features like IsAlone and Deck improve model performance.

## Author

**Abdul Samad**  
- Email: samad784600@gmail.com  
- GitHub: [AbdulSamad502](https://github.com/AbdulSamad502)   

You can reach out for questions, collaborations, or feedback about this project.