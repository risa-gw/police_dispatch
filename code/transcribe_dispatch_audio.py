##########################################
# TRANSCRIBE POLICE DISPATCH AUDIO FILES #
##########################################

'''
to run this code in terminal, navigate to code folder and run: 
source whisper-env/bin/activate
python3 transcribe_dispatch_audio.py path/to/audio
'''

'''
before running, install packages in terminal 
brew install ffmpeg (for converting audio files so whisper can process them)
python3 -m venv whisper-env (create virtual environment)
source whisper-env/bin/activate (active virtual environment)
pip install mlx-whisper (install whisper into virtual environment)
'''

# import libraries
from pathlib import Path # for file paths
import sys # to get audio folder path from terminal
import json # for dealing with JSON files

import mlx_whisper # Whisper speech-to-text

# choose Whisper model
#model = "mlx-community/whisper-large-v3-turbo" # faster but less accurate
model = "mlx-community/whisper-large-v3-mlx" # slower but more accurate

# set project folder = two levels up from this script (code/ -> police_dispatch_project/)
project_dir = Path(__file__).resolve().parent.parent

# set output directory
out_dir = project_dir / "data" / "raw" / "transcripts"
out_dir.mkdir(parents=True, exist_ok=True)  # create the folder if it doesn't exist

# create folder path of audio files from command line
folder = Path(sys.argv[1])

# transcription loop
for audio in sorted(folder.iterdir()):

    # skip any non-audio files
    if audio.suffix.lower() not in {".mp3"}:
        continue

    # set output paths
    json_path = out_dir / f"{audio.stem}.json"
    txt_path = out_dir / f"{audio.stem}.txt"

    # skip any files that already have a transcript
    if json_path.exists():
        continue

    # print status update to terminal
    print(f"transcribing {audio.name}...")

    # transcribe the audio
    transcription = mlx_whisper.transcribe(
        str(audio),
        path_or_hf_repo = model, # chooses what model to use
        language = "en", # tells model to expect english
        condition_on_previous_text = False, # helps model not hallucinate on long audio files
        word_timestamps=True,
        hallucination_silence_threshold=2, # skips silent gaps longer than ~2 seconds when hallucination is suspected
    )

    # keep only rounded start/end times and the text (stripped of leading space)
    segments = [
        {"start": round(s["start"], 2), 
        "end": round(s["end"], 2),
        "text": s["text"].strip()
        }
        for s in transcription["segments"]
    ]

    # save JSON
    json_path.write_text(json.dumps(segments, indent=2))

    # save txt
    with open(txt_path, "w") as f:
        for s in segments:
            f.write(f"[{s['start']:.1f} - {s['end']:.1f}] {s['text']}\n")

print("Done.")