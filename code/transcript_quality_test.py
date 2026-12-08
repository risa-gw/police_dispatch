############################
# CHECK TRANSCRIPT QUALITY #
############################

# run once to install
# pip install jiwer

# import packages
import re
from pathlib import Path

import jiwer
import pandas as pd

from great_tables import GT, style, loc

# File paths -----------------------------------------------------------------------------------

project = Path(__file__).resolve().parent.parent
test_dir = project / "data" / "paid_whisper_transcribed_test"
local_dir = test_dir / "transcripts_local" # transcripts from the same process as my full data
paid_dir = test_dir / "transcripts_paid" # paid transcripts (reference)
out_dir = project / "results" / "transcript_comparison"

# Cleaning functions ---------------------------------------------------------------------------

# function to drop header and speaker labels
def clean_paid(text):
    text = text.split("TRANSCRIPTION:", 1)[1]
    return re.sub(r"Speaker \d+:", " ", text)

# function to drop time stamps
def clean_local(text):
    return re.sub(r"^\[[\d.]+ - [\d.]+\] ?", "", text, flags=re.MULTILINE)

# function to make clean text so formatting differences don't count as errors
def normalize(text):
    text = text.lower()
    text = re.sub(r"(\d)-(?=\d)", r"\1 ", text)
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"\b(uh|um|uhm|er|ah|hmm|unclear)\b", " ", text)  # drop filler words and [unclear] markers
    return re.sub(r"\s+", " ", text).strip()

# Compare --------------------------------------------------------------------------------------

rows = []

for paid_path in sorted(paid_dir.glob("*_paid.txt")):

    # matching local file to paid file 
    name = paid_path.stem.removesuffix("_paid")
    local_path = local_dir / f"{name}.txt"

    # clean both files
    ref = normalize(clean_paid(paid_path.read_text())) # naming paid transcript as reference
    hyp = normalize(clean_local(local_path.read_text()))

    # align word by word and count differences
    out = jiwer.process_words(ref, hyp)

    rows.append(dict(
        file=name,
        paid_words=len(ref.split()),
        local_words=len(hyp.split()),
        wer=out.wer,
        substitutions=out.substitutions,
        deletions=out.deletions, 
        insertions=out.insertions,
    ))

    # save word-by-word alignment, to read through where they disagree
    (out_dir / f"{name}_alignment.txt").write_text(jiwer.visualize_alignment(out))

# Results --------------------------------------------------------------------------------------

results = pd.DataFrame(rows)

# overall WER: total errors / total reference words 
# (weights longer files more)
errors = results[["substitutions", "deletions", "insertions"]].sum().sum()
overall = errors / results["paid_words"].sum()

# print results
print(results.round(3).to_string(index=False))
print(f"\noverall WER = {overall:.3f}")

# save results to csv
results.to_csv(out_dir / "wer_by_file.csv", index=False)

# create pretty table and save png 

# city from the file name ("sacramento_11_23_26_..." -> "Sacramento")
results["city"] = results["file"].str.split("_").str[0].str.title()

# total words and errors per city, plus an "All cities" row
by_city.loc["All cities"] = by_city.sum()
by_city = by_city.loc[["All cities"] + [c for c in by_city.index if c != "All cities"]]

# WER = total errors / total paid words
by_city["WER"] = by_city[["substitutions", "deletions", "insertions"]].sum(axis=1) / by_city["paid_words"]

# styling all cities row 
bold_label = style.text(weight="bold")
line_under = style.borders(sides="bottom", color="black", weight="2px")

# table
(GT(by_city.reset_index(), rowname_col="city")
    .tab_header(title="Transcription quality comparison")
    .fmt_number(columns="WER", decimals=3)
    .cols_label(paid_words="total words")
    .cols_align(align="center")
    .tab_style(style=[bold_label, line_under], locations=loc.stub(rows=[0]))  # bold label + line under it
    .tab_style(style=line_under, locations=loc.body(rows=[0]))                # line continues across the row
    .gtsave(out_dir / "wer_by_city.png"))
