from flask import Flask, render_template, request, redirect, url_for
from pymongo import MongoClient
from transformers import pipeline
import whisper
import os
import time
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ---------------- MongoDB ----------------
client = MongoClient("mongodb://localhost:27017/")
db = client["transcribeflow"]
users_collection = db["users"]

# ---------------- Upload Folder ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {"mp3", "wav", "mp4"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------- Load Models ----------------
print("🔄 Loading Whisper model...")
asr_model = whisper.load_model("tiny")
print("✅ Whisper model loaded!")

print("🔄 Loading T5 summarization model...")
summarizer = pipeline("summarization", model="t5-small")
print("✅ T5 model loaded!")


# ---------------- Routes ----------------

@app.route("/")
def login_page():
    return render_template("login.html")


@app.route("/login", methods=["POST"])
def login():
    username = request.form["username"].strip()
    password = request.form["password"].strip()

    user = users_collection.find_one({"username": username, "password": password})

    if user:
        return redirect(url_for("upload_page"))
    else:
        return render_template("login.html", error="Invalid username or password")


@app.route("/logout")
def logout():
    return redirect(url_for("login_page"))


@app.route("/register")
def register_page():
    return render_template("register.html")


@app.route("/register", methods=["POST"])
def register():
    username = request.form["username"].strip()
    password = request.form["password"].strip()

    if users_collection.find_one({"username": username}):
        return render_template("register.html", error="Username already exists")

    users_collection.insert_one({
        "username": username,
        "password": password
    })

    return redirect(url_for("login_page"))


@app.route("/upload-page")
def upload_page():
    return render_template("index.html")


# ---------------- Upload File ----------------
@app.route("/upload", methods=["POST"])
def upload():

    if "audio" not in request.files:
        return "No file part"

    file = request.files["audio"]

    if file.filename == "":
        return "No file selected"

    if file and allowed_file(file.filename):

        original_name = secure_filename(file.filename)
        timestamp = str(int(time.time()))
        filename = timestamp + "_" + original_name

        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(file_path)

        try:
            print("🎙 Transcribing uploaded file...")
            result = asr_model.transcribe(file_path, fp16=False)
            transcript = result["text"]

            return render_template("index.html",
                                   transcription=transcript)

        except Exception as e:
            return str(e)

    return "Invalid file format."


# ---------------- Live Recording ----------------
@app.route("/record", methods=["POST"])
def record_audio():

    if "audio_data" not in request.files:
        return "No audio data received"

    audio_file = request.files["audio_data"]

    timestamp = str(int(time.time()))
    filename = timestamp + "_recorded.wav"

    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    audio_file.save(file_path)

    try:
        print("🎙 Transcribing recorded audio...")
        result = asr_model.transcribe(file_path, fp16=False)
        transcript = result["text"]

        return render_template("index.html",
                               transcription=transcript)

    except Exception as e:
        return str(e)


# ---------------- Summarize ----------------
@app.route("/summarize", methods=["POST"])
def summarize():

    transcript = request.form["transcript"]

    try:
        print("🧠 Summarizing...")

        summary_result = summarizer(
            transcript,
            max_length=120,
            min_length=30,
            do_sample=False
        )

        summary = summary_result[0]["summary_text"]

        return render_template("index.html",
                               transcription=transcript,
                               summary=summary)

    except Exception as e:
        return str(e)


# ---------------- Download Full Report ----------------
@app.route("/download-report", methods=["POST"])
def download_report():

    transcript = request.form["transcript"]
    summary = request.form["summary"]

    full_content = f"""
TRANSCRIPTION
------------------------------------

{transcript}


SUMMARY
------------------------------------

{summary}
"""

    return app.response_class(
        full_content,
        mimetype="text/plain",
        headers={
            "Content-Disposition": "attachment; filename=TranscribeFlow_Report.txt"
        }
    )


if __name__ == "__main__":
    app.run(debug=True)