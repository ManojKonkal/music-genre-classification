import time
import numpy as np
from keras import backend as K
from music_tagger_cnn import MusicTaggerCNN
from music_tagger_crnn import MusicTaggerCRNN
import audio_processor as ap
import pdb


def librosa_exists():
    try:
        __import__('librosa')
    except ImportError:
        return False
    else:
        return True


def main(net):
    ''' *WARNING*
    This model uses Batch Normalization, so the prediction
    depends on batch size. Use >= 4 samples for stable output.'''

    print('Running main() with network: %s and backend: %s' % (net, K.backend()))

    # Audio files
    audio_paths = [
        'data/bensound-cute.mp3',
        'data/bensound-actionable.mp3',
        'data/bensound-dubstep.mp3',
        'data/bensound-thejazzpiano.mp3'
    ]

    melgram_paths = [
        'data/bensound-cute.npy',
        'data/bensound-actionable.npy',
        'data/bensound-dubstep.npy',
        'data/bensound-thejazzpiano.npy'
    ]

    # Prepare mel-spectrogram input
    melgrams = np.zeros((0, 1, 96, 1366))

    # Use librosa if installed
    if librosa_exists():
        for audio_path in audio_paths:
            melgram = ap.compute_melgram(audio_path)
            melgrams = np.concatenate((melgrams, melgram), axis=0)
    else:
        for melgram_path in melgram_paths:
            melgram = np.load(melgram_path)
            melgrams = np.concatenate((melgrams, melgram), axis=0)

    # Load model backbone
    if net == 'cnn':
        model = MusicTaggerCNN(weights='msd', include_top=False)
    elif net == 'crnn':
        model = MusicTaggerCRNN(weights='msd', include_top=False)

    print('Predicting features...')
    start = time.time()

    features = model.predict(melgrams)

    print("Prediction done. It took %.2f seconds." % (time.time() - start))
    print("Feature shape:", features.shape)
    print("First 10 feature values from first sample:\n", features[0, :10])

    return


if __name__ == '__main__':
    networks = ['cnn', 'crnn']
    for net in networks:
        main(net)
