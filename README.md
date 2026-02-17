# Salary Prediction System

A deep learning system that predicts employee salaries using Artificial Neural Networks (ANN) based on age, education, and experience.

## What It Does

This system uses a neural network to predict how much salary a person should earn based on their age, education level, and years of experience.

## Requirements

```bash
pip install tensorflow pandas numpy
```

## How to Use

1. **Run the program:**
   ```bash
   python salary_prediction.py
   ```

2. **Wait for the model to train** (takes a few seconds)

3. **Enter your details when prompted:**
   - Age (e.g., 30)
   - Education Level:
     - 1 = Matric
     - 2 = Intermediate
     - 3 = Bachelor
     - 4 = Master
   - Years of Experience (e.g., 5)

4. **Get the predicted salary in PKR**

## Example

```
=== Salary Prediction System ===

Education Level Guide:
1 = Matric
2 = Intermediate
3 = Bachelor
4 = Master

Enter Age: 30
Enter Education Level (1-4): 3
Enter Years of Experience: 5

Predicted Salary: 75000.00 PKR
```

## How It Works

- Uses **Artificial Neural Network (ANN)** with TensorFlow
- 3-layer neural network (16 → 8 → 1 neurons)
- Trains for 500 epochs on the salary dataset
- Automatically cleans data (removes duplicates and missing values)
- Dataset: `salary.csv`

## Files Included

- `salary_prediction.py` - Main prediction script
- `salary.csv` - Training dataset

## Notes

- Education level must be between 1-4
- The model retrains every time you run the program
- Make sure `salary.csv` is in the same directory as `salary_prediction.py`
- Predictions are in Pakistani Rupees (PKR)
