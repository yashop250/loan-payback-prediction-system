from flask import Flask, request, jsonify
from flask_cors import CORS
import mysql.connector
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
import os

app = Flask(__name__)
CORS(app)

# --------------------------
# Database connection
# --------------------------
def get_db_connection():
    try:
        return mysql.connector.connect(
            host="localhost",
            user="root",
            password="",     # XAMPP default
            database="loan_payback"
        )
    except mysql.connector.Error as err:
        print("DB Error:", err)
        raise

# --------------------------
# REGISTER
# --------------------------
@app.route('/register', methods=['POST'])
def register():
    data = request.get_json()

    if not data:
        return jsonify({"error": "Invalid input"}), 400

    email = data.get('email')
    username = data.get('name')
    password = data.get('password')

    if not email or not username or not password:
        return jsonify({"error": "All fields are required"}), 400

    hashed_password = generate_password_hash(password)

    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        cursor.execute("SELECT id FROM users WHERE email=%s", (email,))
        if cursor.fetchone():
            conn.close()
            return jsonify({"error": "User already exists"}), 400

        cursor.execute("""
            INSERT INTO users (email, username, password, created_at)
            VALUES (%s, %s, %s, %s)
        """, (email, username, hashed_password, datetime.now()))

        conn.commit()
        conn.close()

        return jsonify({"message": "User registered successfully"}), 201
    
    except Exception as e:
        print(f"Registration error: {e}")
        return jsonify({"error": "Registration failed"}), 500

# --------------------------
# LOGIN
# --------------------------
@app.route('/login', methods=['POST'])
def login():
    data = request.get_json()

    if not data:
        return jsonify({"error": "Invalid input"}), 400

    email = data.get('email')
    password = data.get('password')

    if not email or not password:
        return jsonify({"error": "Email and password are required"}), 400

    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        cursor.execute("SELECT * FROM users WHERE email=%s", (email,))
        user = cursor.fetchone()
        conn.close()

        if user and check_password_hash(user['password'], password):
            return jsonify({
                "message": "Login successful",
                "username": user['username']
            }), 200

        return jsonify({"error": "Invalid email or password"}), 401
    
    except Exception as e:
        print(f"Login error: {e}")
        return jsonify({"error": "Login failed"}), 500

# --------------------------
# SINGLE PREDICTION - WITH ALL FIELDS
# --------------------------
@app.route('/predict/single', methods=['POST'])
def single_prediction():
    data = request.get_json()

    if not data:
        return jsonify({"error": "Invalid input"}), 400

    # Validate required fields
    required_fields = ['name', 'annual_income', 'debt_to_income_ratio', 'credit_score', 
                      'loan_amount', 'interest_rate', 'gender', 'marital_status',
                      'education_level', 'employment_status', 'loan_purpose', 'grade_subgrade']
    
    for field in required_fields:
        if field not in data or data[field] == '':
            return jsonify({"error": f"Missing required field: {field}"}), 400

    try:
        credit_score = float(data.get('credit_score', 0))
        annual_income = float(data.get('annual_income', 0))
        debt_to_income = float(data.get('debt_to_income_ratio', 0))
        loan_amount = float(data.get('loan_amount', 0))
        interest_rate = float(data.get('interest_rate', 0))
        
        # Enhanced prediction logic
        if credit_score > 700 and debt_to_income < 0.4:
            prediction = "Will Pay"
            prob_paid = 0.85
        elif credit_score > 600 and debt_to_income < 0.5:
            prediction = "Will Pay"
            prob_paid = 0.70
        elif credit_score > 500:
            prediction = "Will Pay"
            prob_paid = 0.55
        else:
            prediction = "Will Not Pay"
            prob_paid = 0.30
            
        prob_not_paid = 1 - prob_paid

        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO predicted
            (name, annual_income, debt_to_income_ratio, credit_score,
             loan_amount, interest_rate, gender, marital_status,
             education_level, employment_status, loan_purpose,
             grade_subgrade, prediction, probability_paid_back,
             probability_not_paid_back, created_at)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, (
            data.get('name'),
            annual_income,
            debt_to_income,
            credit_score,
            loan_amount,
            interest_rate,
            data.get('gender'),
            data.get('marital_status'),
            data.get('education_level'),
            data.get('employment_status'),
            data.get('loan_purpose'),
            data.get('grade_subgrade'),
            prediction,
            prob_paid,
            prob_not_paid,
            datetime.now()
        ))

        conn.commit()
        conn.close()

        return jsonify({
            "prediction": prediction,
            "probability_paid_back": prob_paid,
            "probability_not_paid_back": prob_not_paid
        }), 200
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

# --------------------------
# BATCH PREDICTION - WITH ALL FIELDS
# --------------------------
@app.route('/predict/batch', methods=['POST'])
def batch_prediction():
    data_list = request.get_json()

    if not data_list or not isinstance(data_list, list):
        return jsonify({"error": "Invalid input - expected list"}), 400

    results = []
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        for data in data_list:
            try:
                credit_score = float(data.get('credit_score', 0))
                annual_income = float(data.get('annual_income', 0))
                debt_to_income = float(data.get('debt_to_income_ratio', 0))
                loan_amount = float(data.get('loan_amount', 0))
                interest_rate = float(data.get('interest_rate', 0))
                
                # Enhanced prediction logic
                if credit_score > 700 and debt_to_income < 0.4:
                    prediction = "Will Pay"
                    prob_paid = 0.85
                elif credit_score > 600 and debt_to_income < 0.5:
                    prediction = "Will Pay"
                    prob_paid = 0.70
                elif credit_score > 500:
                    prediction = "Will Pay"
                    prob_paid = 0.55
                else:
                    prediction = "Will Not Pay"
                    prob_paid = 0.30
                    
                prob_not_paid = 1 - prob_paid

                cursor.execute("""
                    INSERT INTO predicted
                    (name, annual_income, debt_to_income_ratio, credit_score,
                     loan_amount, interest_rate, gender, marital_status,
                     education_level, employment_status, loan_purpose,
                     grade_subgrade, prediction, probability_paid_back,
                     probability_not_paid_back, created_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """, (
                    data.get('name', ''),
                    annual_income,
                    debt_to_income,
                    credit_score,
                    loan_amount,
                    interest_rate,
                    data.get('gender', ''),
                    data.get('marital_status', ''),
                    data.get('education_level', ''),
                    data.get('employment_status', ''),
                    data.get('loan_purpose', ''),
                    data.get('grade_subgrade', ''),
                    prediction,
                    prob_paid,
                    prob_not_paid,
                    datetime.now()
                ))

                results.append({
                    "name": data.get('name'),
                    "prediction": prediction,
                    "probability_paid_back": prob_paid,
                    "probability_not_paid_back": prob_not_paid
                })
                
            except Exception as e:
                print(f"Error processing record: {e}")
                continue

        conn.commit()
        conn.close()

        return jsonify(results), 200
        
    except Exception as e:
        print(f"Batch prediction error: {e}")
        return jsonify({"error": f"Batch prediction failed: {str(e)}"}), 500

# --------------------------
# Health check endpoint
# --------------------------
@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "Server is running", "timestamp": datetime.now().isoformat()}), 200

# --------------------------
# Run Flask - FIXED RELOADER ISSUE
# --------------------------
if __name__ == "__main__":
    # Disable reloader to prevent constant restarts
    # Set host to 0.0.0.0 to allow external access
    app.run(
        debug=True,
        host='0.0.0.0',
        port=5000,
        use_reloader=False  # This fixes the constant restart issue
    )