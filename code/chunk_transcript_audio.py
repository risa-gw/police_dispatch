#############################################################
# SEGMENT POLICE DISPATCH AUDIO AND TRANSCRIPTS INTO CHUNKS #
#############################################################

'''
to run this code in terminal, navigate to code folder and run: 
source whisper-env/bin/activate
python3 code/chunk_transcript_audio.py
'''

# import libraries
import csv # to write final csv
import json # to work with jsons
import subprocess # to cut audio clips
from pathlib import Path # to make file paths

# save relative file paths
project_dir = Path(__file__).resolve().parent.parent # set project directory to police_dispatch_project

# inputs
audio_dir = project_dir / "data" / "raw" / "audio"
transcript_dir = project_dir / "data" / "raw" / "transcripts"

# outputs
chunk_dir = project_dir / "data" / "chunks"
(chunk_dir / "text").mkdir(parents=True, exist_ok=True)
(chunk_dir / "audio").mkdir(parents=True, exist_ok=True)

# set chunk window (in seconds)
window = 30 

# set chunk overlap (in seconds)
overlap = 10   

# function to chunk audio + transcripts together
def chunk_it(transcript):

    # group transcript segments into chunks

    # empty df for chunks
    chunks = []

    # start index at 0
    i = 0

    # iterate through transcript making overlapping chunks
    while i < len(transcript): # while the index is shorter than the length of the transcript
        window_end = transcript[i]["start"] + window # end of chunk is index + window length

        # include every segment that starts before the window ends (so nothing is cut off)
        j = i
        while j + 1 < len(transcript) and transcript[j + 1]["start"] < window_end:
            j += 1
        chunks.append((i, j)) # save chunk as first and last transcript segment 

        # stop when end of the file is reached
        if j == len(transcript) - 1:
            break  

        # start next chunk with overlap without cutting off any segments
        overlap_start = transcript[j]["end"] - overlap # subtract overlap time from pervious chunk's end
        next_i = i + 1 # start checking if overlap time is reached at second segment of previous chunk
        while next_i <= j and transcript[next_i]["start"] < overlap_start:
            next_i += 1 # keeping moving forward through previous chunk until either chunk is over or overlap time is reached
        i = next_i  # start new chunk at the position where the overlap time starts 

    # return the list of chunks with their start and end positions
    return chunks

# create empty df for manifest (list of chunks)
manifest_rows = []

# running chunk function over data files 
for transcript_path in sorted(transcript_dir.glob("*.json")):
    
    # save file path without extension 
    stem = transcript_path.stem

    # pull audio path
    audio_path = audio_dir / f"{stem}.mp3"

    # load transcript 
    transcript = json.loads(transcript_path.read_text())

    # skip if transcript is empty
    if not transcript:
        continue

    # print name of transcript being chunked
    print(f"chunking {stem}")

    # run chunking function and return id, start index, end index
    for n, (first, last) in enumerate(chunk_it(transcript), 1):

        # name each chunk 
        chunk_id = f"{stem}_c{n:03d}"

        # save chunks' start/end times 
        start = transcript[first]["start"]
        end = transcript[last]["end"]

        # create header for table
        lines = [f"File: {stem}   Chunk: {chunk_id}   Time: {start:.1f}s-{end:.1f}s", ""]
        
        # run through each chunk and enter it into row in table
        for k in range(first, last + 1):
            s = transcript[k]
            lines.append(f"[s{k} | {s['start']:.1f}] {s['text']}")
        (chunk_dir / "text" / f"{chunk_id}.txt").write_text("\n".join(lines) + "\n")

        # chunk audio files

        # output path for audio file chunk
        clip_path = chunk_dir / "audio" / f"{chunk_id}.mp3"

        # if audio file hasn't already been processed, chunk it 
        if audio_path.exists() and not clip_path.exists():
            subprocess.run( # run this command and wait for it to finish
                ["ffmpeg", "-loglevel", "error", "-y", # run ffmpeg, print only errors, overwrite the output file if it already exists 
                 "-ss", str(start), "-t", str(end - start), # begin at start, keep until end of chunk
                 "-i", str(audio_path), # input full recording
                 "-c", "copy", # copy audio without re-encoding for speed
                 str(clip_path)], # save clip 
                check=True, # stop script if hits an error
            )

        # add these chunks to manifest to track across transcript and audio files
        manifest_rows.append({
            "chunk_id": chunk_id,
            "file": stem,
            "feed": stem.split("_")[0],
            "start": round(start, 2),
            "end": round(end, 2),
            "first_segment": f"s{first}",
            "last_segment": f"s{last}",
            "n_segments": last - first + 1,
            "text": "\n".join(lines[2:]), # remove header from text chunks
        })

        # save in manifest file
        with open(chunk_dir / "manifest.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)


# print update message 
print(f"Done. {len(manifest_rows)} chunks -> {chunk_dir}")