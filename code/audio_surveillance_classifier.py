################################################
# CLASSIFY SURVEILLANCE MENTIONS THROUGH AUDIO #
################################################

'''
to run in terminal, from the project folder:
source whisper-env/bin/activate
caffeinate -i python3 code/audio_surveillance_classifier.py (keeps computer awake during the long embedding step)
'''

# run once to install
# pip install python-dateutil decorator
# pip install torch transformers librosa scikit-learn pandas

# import libraries
import math
from pathlib import Path
import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from great_tables import GT, style, loc

import torch # whisper embeddings need to run on PyTorch
os.environ["KERAS_BACKEND"] = "torch"  # run Keras on PyTorch
import keras # keras for running classifier model
import librosa
from tqdm import tqdm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from transformers import WhisperFeatureExtractor, WhisperModel

# set seed
keras.utils.set_random_seed(3636)

# pick model/checkpoint
checkpoint = "openai/whisper-small" # options in order of speed: tiny, base, small

# set batch size
batch_size = 16                   

# File paths -----------------------------------------------------------------------------------------

project = Path(__file__).resolve().parent.parent
splits_path = project / "results" / "audio" / "splits_trained.csv"
audio_dir = project / "data" / "chunks" / "audio"
model_name = checkpoint.split("/")[-1]                
emb_path = project / "results" / "audio" / "embeddings" / f"{model_name}_embeddings.pt"
emb_path.parent.mkdir(parents=True, exist_ok=True)
out_dir = project / "results" / "audio"
out_dir.mkdir(parents=True, exist_ok=True)

# Prep data ---------------------------------------------------------------------------------------

# load annotated data
df = pd.read_csv(project / "data" / "manifest_annotated.csv")

# add a column with the path to each chunk's mp3
df["audio_path"] = df.chunk_id.map(lambda c: project / "data" / "chunks" / "audio" / f"{c}.mp3")

# turn TRUE/FALSE into 1/0 for this model
df["y"] = df.label.astype(int)

# Split data --------------------------------------------------------------------------------------

# 5 folds of whole recordings with balance of cities and positive cases across sets
# fold 0 = test, fold 1 = val, folds 2-4 = train -> 20/20/60 split

# split into 5 sets
folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=3636)

# to balance on cities and positive cases 
strata = df["feed"].astype(str) + "_" + df["label"].astype(str)

# assign each recording to a fold
for k, (_, idx) in enumerate(folds.split(df, strata, groups=df["file"])):
    df.loc[idx, "fold"] = k

# name folds test, validation, train
df["split"] = df["fold"].map({0: "test", 1: "val"}).fillna("train")

# save which recording went to which set in case I need to reference
df[["file", "split"]].drop_duplicates().to_csv(splits_path, index=False)

# check distribution
print(df.groupby(["split", "feed"])["y"].agg(chunks="size", true="sum"))

# Compute embeddings ---------------------------------------------------------------------------------

# convert audio into a log-mel spectrogram to input to whisper
fe = WhisperFeatureExtractor.from_pretrained(checkpoint)

# load pretrained model from whisper keeping only encoder 
encoder = WhisperModel.from_pretrained(checkpoint).encoder.to("mps").eval()

# load cached embeddings (in case trying to restart an earlier run that was cut off)
cache = torch.load(emb_path) if emb_path.exists() else {}

# make list of chunks that still need an embedding 
todo = [c for c in df["chunk_id"] if c not in cache]

# function to compute embeddings 
def embed_batch(chunk_ids):

    # load each audio file resampled to 16,000 samples/second and keeping max 30 seconds 
    # (to be comptabile with whisper)
    audio = [librosa.load(audio_dir / f"{c}.mp3", sr=16000)[0][: 16000 * 30] for c in chunk_ids]

    # spectrograms for batch, padded with silence so they're all 30 seconds
    # shape (batch, 80 pitch bands, 3000 time steps)
    feats = fe(audio, sampling_rate=16000, return_tensors="pt").input_features.to("mps")

    # run encoder
    # (no_grad b/c using the pretrained embeddings)
    with torch.no_grad():
        hidden = encoder(feats).last_hidden_state     

    # average encoder output frames that are not padding into one set of 768 numbers
    return {c: h[: max(1, math.ceil(len(a) / 16000 * 50))].mean(0).cpu()
        for c, a, h in zip(chunk_ids, audio, hidden)}

# run embedding function
for b, i in enumerate(tqdm(range(0, len(todo), batch_size), desc="embedding")):
    cache.update(embed_batch(todo[i : i + batch_size]))  # add this batch's embeddings
    if b % 25 == 0:
        torch.save(cache, emb_path) # save progress every 25 batches
torch.save(cache, emb_path) # final save

# deleting encoder to free up memory
del encoder

# Train classifier head ---------------------------------------------------------------------------------

# reformatting data to go into classifier

# put all embeddings in a table
X = torch.stack([cache[c] for c in df["chunk_id"]]).numpy()

# reformat annotations (0/1) as array 
y = df["y"].values.astype("float32").reshape(-1, 1)

# dummies for train/val/test set 
is_train, is_val, is_test = ((df["split"] == s).values for s in ["train", "val", "test"])

# normalize embeddings (using training data only)
mu, sd = X[is_train].mean(0), X[is_train].std(0) + 1e-6
X = (X - mu) / sd

# set class weights since positive hits are so rare
pos_weight = 100

# model settings 
max_epochs = 75                      
patience = 20 # stop if validation metric hasn't improved in this many epochs
threshold = 0.2 # predict "mention" when probability > threshold

# function to run model (so it fits from scratch each time)
def build_model():

    # classifier model architecture
    model = keras.Sequential([
    keras.Input(shape=(X.shape[1],)),
    keras.layers.Dense(512, activation="relu"),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(1, activation="sigmoid"), 
    ])

    # compile model
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-2),
        loss="binary_crossentropy",
        metrics=[keras.metrics.F1Score(average="micro", threshold=threshold, name="f1")],
        )

    return model


# early stopping (stop when validation F1 hasn't improved for `patience` epochs and then go back to the best weights)
early_stop = keras.callbacks.EarlyStopping(
    monitor="val_f1", mode="max", patience=patience, restore_best_weights=True
)
 

# resetting seed so models are the same 
keras.utils.set_random_seed(3636)

# fit model with early stopping 
model = build_model()
history = model.fit(
    X[is_train], y[is_train],
    validation_data=(X[is_val], y[is_val]),
    epochs=max_epochs,
    batch_size=int(is_train.sum()),
    class_weight={0: 1.0, 1: float(pos_weight)},
    callbacks=[early_stop],
    verbose=0,
)

# save best epoch
best_epoch = int(np.argmax(history.history["val_f1"])) + 1

# resetting seed so models are the same 
keras.utils.set_random_seed(3636)

# fit model without early stopping for plotting purposes
plot_model = build_model()
plot_history = plot_model.fit(
    X[is_train], y[is_train],
    validation_data=(X[is_val], y[is_val]),
    epochs=max_epochs,
    batch_size=int(is_train.sum()),
    class_weight={0: 1.0, 1: float(pos_weight)},
    verbose=0,
)


# Plot loss/F1 -------------------------------------------------------------------------

h = plot_history.history
epochs = range(1, len(h["loss"]) + 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(epochs, h["loss"], label="train")
ax1.plot(epochs, h["val_loss"], label="validation")
ax1.set(title="Loss", xlabel="epoch", ylabel="binary cross-entropy")
ax1.legend()

ax2.plot(epochs, h["f1"], label="train")
ax2.plot(epochs, h["val_f1"], label="validation")
ax2.axvline(best_epoch, color="gray", linestyle="--", label=f"best val F1 (epoch {best_epoch})")
ax2.set(title="F1", xlabel="epoch", ylabel="F1")
ax2.legend()

plt.tight_layout()
plt.savefig(out_dir / f"{model_name}_training_curves.png", dpi=150)
#plt.show()

# Run on test set -------------------------------------------------------------------------

# predictions on test from the early stopped model
test = df[df["split"] == "test"].copy()
test["prob"] = model.predict(X[is_test], verbose=0).ravel() # P(mention) for each test chunk
test["pred"] = (test["prob"] > threshold).astype(int) # 1 if above threshold

# function to compute metrics for a group of chunks
def score(g):
    precision, recall, f1, _ = precision_recall_fscore_support(g.y, g.pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(g.y, g.pred, labels=[0, 1]).ravel()
    return dict(n_chunks=len(g), true_pos=tp, false_pos=fp, false_neg=fn, true_neg=tn,
                precision=precision, recall=recall, f1=f1)

# metrics overall and per feed
metrics = pd.DataFrame([{"feed": "all", **score(test)}] +
                       [{"feed": f, **score(g)} for f, g in test.groupby("feed")])
print(metrics)

# save results
test.drop(columns="audio_path").to_csv(out_dir / f"{model_name}_test_predictions.csv", index=False)
metrics.to_csv(out_dir / f"{model_name}_test_metrics.csv", index=False)

# save pretty table of results

# readable feed names
feed_names = {"all": "All feeds", "32602": "Indianapolis, IN", "5688": "Sacramento, CA", "32252": "Toledo, OH"}
table = metrics.assign(feed=metrics["feed"].astype(str).map(feed_names))

# styles for the first row (all feeds)
bold_label = style.text(weight="bold")
line_under = style.borders(sides="bottom", color="black", weight="2px")

(GT(table, rowname_col="feed")
    .tab_header(title="Audio classifier: test set performance")
    .cols_label(n_chunks="Chunks", true_pos="TP", false_pos="FP", false_neg="FN", true_neg="TN",
                precision="Precision", recall="Recall", f1="F1")
    .fmt_number(columns=["precision", "recall", "f1"], decimals=2)
    .fmt_integer(columns=["n_chunks", "true_pos", "false_pos", "false_neg", "true_neg"])
    .cols_align(align="center")
    .tab_spanner(label="Confusion Matrix", columns=["true_pos", "false_pos", "false_neg", "true_neg"])
    .tab_style(style=[bold_label, line_under], locations=loc.stub(rows=[0]))
    .tab_style(style=line_under, locations=loc.body(rows=[0]))
    .tab_source_note("TP = true positive, FP = false positive, FN = false negative, TN = true negative")
    .gtsave(out_dir / f"{model_name}_test_metrics.png"))
