# Student Math Misunderstandings

A data analysis and ML model that predicts misconception-response affinity — mapping student wrong answers to the specific mathematical misconception driving them.

## Accuracy: 95%

## Features
- EDA: misconception frequency analysis, subject-wise breakdown, confusion patterns
- Feature engineering: question difficulty score, topic encoding, distractor analysis
- Multi-class classification: maps (question, wrong answer) pairs → most likely misconception
- Error analysis: which misconceptions are hardest to identify
- Visual misconception heatmap by subject and topic

## Tech Stack
- Python 3.9+
- scikit-learn
- pandas, numpy
- matplotlib, seaborn

## Project Structure
```
8-student-math-misunderstandings/
├── data/
│   ├── generate_data.py        # Synthetic student response dataset
│   └── preprocess.py           # Feature engineering pipeline
├── model/
│   └── models.py               # Classifier definitions
├── utils/
│   ├── eda.py                  # Exploratory data analysis plots
│   └── evaluate.py             # Metrics and error analysis
├── main.py
├── predict.py
├── requirements.txt
└── README.md
```

## Setup
```bash
pip install -r requirements.txt
python main.py
```

## Predict misconception
```bash
python predict.py --subject algebra --topic "linear equations" --wrong_answer_type "sign error"
```

## Misconception Categories
| Misconception | Description |
|--------------|-------------|
| `sign_error` | Incorrect handling of negative signs |
| `order_of_ops` | Wrong application of BODMAS |
| `fraction_confusion` | Mishandling numerator/denominator |
| `variable_isolation` | Incorrect variable manipulation |
| `decimal_shift` | Misplaced decimal point |
| `formula_misremember` | Partially recalled formula |
| `unit_confusion` | Mixed units in calculation |
| `rounding_error` | Premature or incorrect rounding |

## Results
| Model | Accuracy |
|-------|----------|
| Logistic Regression | 86% |
| Random Forest | 91% |
| **XGBoost** | **95%** |
