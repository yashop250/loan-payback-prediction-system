import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import warnings
warnings.filterwarnings('ignore')

print("Loading dataset...")
# Load dataset
df = pd.read_csv('../dataset/train.csv')

print(f"Dataset shape: {df.shape}")
print(f"\nColumns: {df.columns.tolist()}")
print(f"\nFirst few rows:")
print(df.head())

# Handle missing values
print("\nHandling missing values...")
print(f"Missing values before:\n{df.isnull().sum()}")

# Fill missing values for each column
for col in df.columns:
    if df[col].dtype == 'object':
        df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown', inplace=True)
    else:
        df[col].fillna(df[col].median(), inplace=True)

print(f"\nMissing values after:\n{df.isnull().sum()}")

# Drop id column if exists
if 'id' in df.columns:
    df = df.drop('id', axis=1)

# Encode target variable (loan_paid_back)
print("\nEncoding target variable...")
target_col = 'loan_paid_back'
if target_col not in df.columns:
    print(f"ERROR: Target column '{target_col}' not found!")
    exit()

# Convert target to binary (1 = paid back, 0 = not paid back)
df[target_col] = df[target_col].astype(int)

# Encode categorical features
print("Encoding categorical features...")
label_encoder = LabelEncoder()
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

print(f"Categorical columns: {categorical_cols}")

for col in categorical_cols:
    df[col] = label_encoder.fit_transform(df[col].astype(str))

# Features and target
X = df.drop(target_col, axis=1)
y = df[target_col]

print(f"\nFeatures shape: {X.shape}")
print(f"Feature columns: {X.columns.tolist()}")
print(f"\nTarget distribution:")
print(y.value_counts())
print(f"Paid back: {(y==1).sum()} ({(y==1).sum()/len(y)*100:.2f}%)")
print(f"Not paid back: {(y==0).sum()} ({(y==0).sum()/len(y)*100:.2f}%)")

# Split data
print("\nSplitting data (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
print("\nTraining Random Forest model...")
model = RandomForestClassifier(
    n_estimators=100, 
    random_state=42,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    n_jobs=-1
)
model.fit(X_train_scaled, y_train)

# Evaluate
print("\nEvaluating model...")
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n{'='*50}")
print(f"MODEL PERFORMANCE")
print(f"{'='*50}")
print(f"Accuracy: {accuracy:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Paid Back', 'Paid Back']))
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print(f"\nTrue Negatives: {cm[0][0]}, False Positives: {cm[0][1]}")
print(f"False Negatives: {cm[1][0]}, True Positives: {cm[1][1]}")

# Feature importance
print("\nTop 10 Important Features:")
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)
print(feature_importance.head(10))

# Save model components
print("\nSaving model components...")
try:
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("✓ Model saved as 'model.pkl'")
    
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("✓ Scaler saved as 'scaler.pkl'")
    
    with open('label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    print("✓ Label encoder saved as 'label_encoder.pkl'")
    
    # Save feature names for later use
    with open('feature_names.pkl', 'wb') as f:
        pickle.dump(X.columns.tolist(), f)
    print("✓ Feature names saved as 'feature_names.pkl'")
    
    # Verify files were saved correctly
    print("\nVerifying saved files...")
    with open('model.pkl', 'rb') as f:
        test_model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        test_scaler = pickle.load(f)
    with open('label_encoder.pkl', 'rb') as f:
        test_encoder = pickle.load(f)
    print("✓ All files verified successfully!")
    
    print("\nTraining complete! You can now run app.py to start the prediction server.")
    
except Exception as e:
    print(f"\n❌ Error saving files: {e}")
    print("Please check your write permissions and try again.")