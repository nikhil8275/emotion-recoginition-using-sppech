# Speech Emotion Recognition

A Python project that recognizes emotion from speech using MFCC audio features
and a CNN-BiLSTM classifier. It supports RAVDESS, TESS, and EMO-DB filename
conventions and predicts one of angry, bored, disgust, fear, happy, neutral,
sad, or surprised.

## Setup

Use Python 3.10-3.12 in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Place a dataset under a directory, keeping the original dataset filenames and
emotion-labeled folders intact. Dataset downloads are not included.

## Train

Run from the project root:

```powershell
$env:PYTHONPATH = "src"
python -m emotion_recognition.train --dataset .\data\RAVDESS
```

The script extracts 40 MFCCs from each three-second, mono, 22.05 kHz audio
segment, trains a CNN-BiLSTM, and saves the best checkpoint to
`models/emotion_model.pt`. Options include `--epochs`, `--batch-size`,
`--learning-rate`, and `--output`.

## Predict

```powershell
$env:PYTHONPATH = "src"
python -m emotion_recognition.predict .\path\to\speech.wav
```

The top three class probabilities are printed. Use `--model` to select a
checkpoint or `--top-k` to change the number of results.

## Tests

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests
```

## Web Upload

Start the browser app from the project root:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`, upload a WAV, FLAC, OGG, or MP3 file, and view
the top three predicted emotions.
