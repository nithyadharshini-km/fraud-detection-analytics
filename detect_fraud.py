import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import argparse

def detect_fraud(input_file, output_file):
    print(f"Loading data from {input_file} for fraud detection...")
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        print(f"Error: Could not find {input_file}.")
        return
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    # Assuming columns like 'bounce_rate', 'conversion', 'visitors' are present
    # We will engineer some simple numeric features for IsolationForest
    numeric_cols = []
    
    # Preprocess strings to floats if needed
    for pct_col in ['bounce_rate', 'conversion', 'conversion_rate']:
        if pct_col in df.columns:
            if df[pct_col].dtype == 'object':
                df[pct_col + '_num'] = df[pct_col].astype(str).str.rstrip('%').astype('float') / 100.0
            else:
                df[pct_col + '_num'] = df[pct_col]
            numeric_cols.append(pct_col + '_num')

    if 'visitors' in df.columns:
        if df['visitors'].dtype == 'object':
            df['visitors_num'] = df['visitors'].astype(str).str.replace(',', '').astype(float)
        else:
            df['visitors_num'] = df['visitors'].astype(float)
        numeric_cols.append('visitors_num')

    if not numeric_cols:
        print("No numerical columns found to run anomaly detection. Please check the dataset.")
        return

    # Fill NA to avoid model errors
    X = df[numeric_cols].fillna(0)

    print("Running Isolation Forest anomaly detection...")
    # Initialize Isolation Forest (contamination = expected proportion of anomalies)
    model = IsolationForest(contamination=0.05, random_state=42)
    
    # Fit and predict (-1 for anomalies, 1 for normal)
    preds = model.fit_predict(X)
    
    # Create Fraud columns
    df['is_fraudulent'] = np.where(preds == -1, True, False)
    # Add a pseudo-probability score (using decision function, normalized)
    scores = model.decision_function(X)
    # Scale to 0-1 (higher means more likely normal in sklearn, so we invert)
    score_scaled = (scores.max() - scores) / (scores.max() - scores.min())
    df['fraud_score'] = score_scaled.round(3)

    fraud_count = df['is_fraudulent'].sum()
    print(f"Detection complete: Flagged {fraud_count} rows as potentially fraudulent.")

    try:
        # Drop temporary numerical columns
        df.drop(columns=[col for col in df.columns if col.endswith('_num')], inplace=True, errors='ignore')
        df.to_csv(output_file, index=False)
        print(f"Fraud analysis results saved to {output_file}")
    except Exception as e:
        print(f"Error saving file: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fraud Detection for Analytics")
    parser.add_argument('--input', type=str, default='cleaned_traffic_data.csv', help='Path to the input CSV file')
    parser.add_argument('--output', type=str, default='fraud_analysis_results.csv', help='Path to save the results CSV file')
    args = parser.parse_args()
    
    detect_fraud(args.input, args.output)
