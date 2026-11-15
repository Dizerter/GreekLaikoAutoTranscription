import librosa
from chord_extractor.extractors import Chordino
from pathlib import Path
import pandas as pd
import soundfile as sf

def main():
    INPUT = Path("data/stems/htdemucs_6s/reference/guitar.wav")
    OUTPUT_HARMONIC = Path("data/harmonic/guitar_harmonic.wav")
    OUTPUT_HARMONIC.parent.mkdir(parents=True,exist_ok=True)
    y,sr = librosa.load(INPUT,sr=None,duration=30)
    y_harmonic= librosa.effects.harmonic(y)
    duration = librosa.get_duration(y=y_harmonic, sr=sr)
    sf.write("data/harmonic/guitar_harmonic.wav",y_harmonic,int(sr))
    OUTPUT_CHORDINO = Path("data/scores/chords/chords.csv")
    OUTPUT_CHORDINO.parent.mkdir(parents=True,exist_ok=True)
    chordino = Chordino()
    result = chordino.extract("data/harmonic/guitar_harmonic.wav")
    list_of_chords = []
    for i in range(len(result)-1):
        chord = {"start": result[i].timestamp,
                 "end": result[i+1].timestamp,
                 "chord": result[i].chord
                }
        list_of_chords.append(chord)
    list_of_chords.append({"start":result[-1].timestamp,"end":duration,"chord":result[-1].chord})
    dataframe = pd.DataFrame(list_of_chords)
    dataframe.to_csv(OUTPUT_CHORDINO,index=False)

if __name__ == "__main__":
    main()
