from flask import Flask, render_template, request
import joblib
import email

app = Flask(__name__)

# Load model và vectorizer
model = joblib.load('spam_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

@app.route('/')
def home():
    return render_template('index.html')

# ---- Phân loại bằng nội dung nhập tay ----
@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    data = [message]
    vect = vectorizer.transform(data).toarray()
    prediction = model.predict(vect)
    result = "Spam 😡" if prediction[0] == 1 else "Không phải spam 😄"
    return render_template('index.html', prediction=result, message=message)

# ---- Phân loại bằng file kéo thả ----
@app.route('/predict_file', methods=['POST'])
def predict_file():
    file = request.files.get('email_file')
    if not file:
        return render_template('index.html', prediction="⚠️ Chưa chọn tệp email nào!")

    # Đọc nội dung tệp
    content = file.read().decode('utf-8', errors='ignore')

    # Nếu là .eml, trích xuất phần text của email
    if file.filename.endswith('.eml'):
        msg = email.message_from_string(content)
        text = ""
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                payload = part.get_payload(decode=True)
                if payload:
                    text += payload.decode('utf-8', errors='ignore')
    else:
        text = content

    # Dự đoán với model
    data = [text]
    vect = vectorizer.transform(data).toarray()
    prediction = model.predict(vect)
    result = "Spam 😡" if prediction[0] == 1 else "Không phải spam 😄"

    return render_template('index.html', prediction=f"Kết quả: {result}")

if __name__ == '__main__':
    app.run(debug=True)
