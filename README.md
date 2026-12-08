# Retrieving mentions of high-tech surveillance from police dispatch radio

This repository develops both text-based and audio-based classifiers for retrieving instances in police dispatch audio recordings where police mention their use of high-tech surveillance tools. Generally, the text-based classifier performs better than the audio-based classifier for this task. 

## Background

Sociological theorists predict that humans react differently to observations and decisions made by machines versus those made by humans. Technological decisions often have less context than human ones but are simultaneously granted more credibility because their processes are seen as more reliable and objective. By finding instances where police get an alert from a surveillance technology, we can find examples of police reacting to technological observations and compare these examples to how police react to human observations, such as 911 calls or alerts from their fellow officers. This project is a first step in analyzing how much credibility police give information from surveillance technology versus humans. 

The raw data for this task (police dispatcher audio recordings) are availible publically online through Broadcastify, however they have not been uploaded to this repo out of concern for the sensitive nature of the information contained in the transcripts. I use police dispatcher recordings from 3 different cities (Indianapolis, IN; Sacramento, CA; Toledo, OH) on 3 different days. 

## Data processing pipeline

1. Scrape audio recordings from Broadcastify with [scrape_dispatch_audio.R](code/scrape_dispatch_audio.R)
    - *Note*: you will need a paid Broadcastify account 
    - Audio recordings saved in [data/raw/audio](data/raw/audio)
2. Transcribe audio with [transcribe_dispatch_audio.py](code/transcribe_dispatch_audio.py)
    - Text transcripts saved in [data/raw/audio](data/raw/audio)
3. Split audio and transcripts into matching 30 second chunks with [chunk_transcript_audio.py](code/chunk_transcript_audio.py) 
    - Chunks saved in [data/chunks/text](data/chunks/text) and [data/chunks/audio](data/chunks/audios)
    - Master list of chunks saved in [manifest.csv](data/chunks/manifest.csv)
4. Annotate the manifest through a combination of keyword searching, audio confirmations, and random spot checks 
    - Annotations saved in [manifest_annotated.csv](data/manifest_annotated.csv)
5. Perform classification
    - For audio classification, run [audio_surveillance_classifier.py](code/audio_surveillance_classifier.py)
        - Metrics are saved in [whisper-small_test_metrics.csv.csv](results/audio/whisper-small_test_metrics.csv.csv)
    - For text classification, run [text_surveillance_classification.R](code/text_surveillance_classification.R) with [text_surveillance_prompt.md](code/text_surveillance_prompt.md)
        - *Note*: this script uses a paid Gemini model 
        - Prompt is iteratively improved through looking at mistakes in training and validation sets
        - Metrics are saved in [text_surveillance_test_metrics.csv](results/text/text_surveillance_test_metrics.csv)

## Results

My primary metric for these classifiers is their F1 score, because I want to balance finding all examples of surveillance technology mentioned with not having too many false positives to sift through. However, I also look at precision and recall, with an emphasis on recall. This is because I don't want to miss any instances of police talking about surveillance technology, so reducing false negatives is very important. False positives matter less because I could always have a human coder look over all the positive examples and hand annotate them (which would still be much more time efficient than annotating the full set).

![Audio classifier test metrics](results/audio/whisper-small_test_metrics.png)

The audio classifier does not perform very well. The overall F1 score is .04, with recall sitting around .26. These are the best results I was able to get, even with many attempts at adding different layers and changing various model parameters. For one, the task is simply a very difficult one for a model to manage with relatively little training data. There are very few positive cases for the model to learn from. Additionally, a audio-based classifier may have trouble picking out a concept that depends on very precise words and concepts. 

![Text classifier test metrics](results/text/text_surveillance_test_metrics.png)

The text classifier performed much better than the audio classifier, although the results are far from perfect. The overall F1 score is .56, and recall is a respectable .76. These metrics suggest that the text classifier might be useful in narrowing down the data set to a smaller selection of potential positives that a human coder could go through to find the true positives. 

Both the audio and text classifier performed noticeably worse on Sacramento, CA, so it's possible that that department's feed is just particularly difficult to parse. These models might perform better on other cities with more comprehensible radio dispatch feeds. 

Overall, this task is just extremely difficult for a neural network. There is not a lot of training data, and positive hits are exceedingly rare. However, the text classifier clearly outperforms the audio classifier for this task. In general, this pipeline is useful for winnowing the full data down to a smaller set of potential instances of police surveillance tech use, which a human coder can then parse through to find true instances of surveillance tech mentions. 