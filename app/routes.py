import os
from flask import Flask, render_template, request
from app.predict import predict_genre  # Import the genre prediction function

# Initialize Flask app
app = Flask(__name__)

# Define the upload folder path
UPLOAD_FOLDER = "app/uploads/"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Ensure the upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def upload_file():
    """
    Handles file upload and prediction:
    - If the method is GET, it renders the upload form.
    - If the method is POST (file upload), it saves the file, predicts the genre, and renders the result.
    """
    if request.method == "POST":
        if "file" not in request.files:
            return "No file part in request"

        file = request.files["file"]

        if file.filename == "":
            return "No selected file"

        if file:
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(file_path)

            # Predict the genre
            predicted_genre = predict_genre(file_path)

            # Redirect to result page with the prediction
            return render_template("result.html", genre=predicted_genre)

    # Ensure the upload form is shown first
    return render_template("upload.html")

if __name__ == "__main__":
    # Run the Flask application
    app.run(debug=True)
