import numpy as np
from your_model_file import MusicTaggerCRNN

model = MusicTaggerCRNN(weights=None)

def predict_genre(audio, sr):
    # convert to mel-spectrogram → reshape → model.predict
    mel = librosa.feature.melspectrogram(y=audio, sr=sr)
    mel = np.expand_dims(mel, axis=(0, -1))
    p = model.predict(mel)
    
    genres = ["rock", "pop", "classical", "hiphop", ...]  # your labels
    return genres[np.argmax(p)]
