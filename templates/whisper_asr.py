import whisper

    # Load Whisper model once
model = whisper.load_model("tiny")

def transcribe_audio(audio_file):
    result = model.transcribe(audio_file,fp16=False)
    return result['text']
# --- Example Usage ---
if __name__ == "__main__":
    audio_file = "videoplayback (3).mp4"  # path to your audio file
    text = transcribe_audio(audio_file)
    print("\n📝 Transcribed Text:\n", text)
    # Save transcription to a text file
    txt_filename = f"{audio_file}.txt"

    with open(txt_filename, "w", encoding="utf-8") as file:
        file.write(text)

    print(f"📁 Transcription saved to: {txt_filename}")