import librosa
import numpy
from pathlib import Path
from dataclasses import dataclass
import soundfile as sf
import numpy as np

@dataclass
class Note:
    start:float
    end:float
    pitch:int


def create_notes(f0,onsets):
    notes = []
    for i in range(len(onsets)-1):
        start = onsets[i]
        end = onsets[i+1]
        temp_pitch_array = f0[start:end]
        median_frequency = numpy.nanmedian(temp_pitch_array)
        if numpy.isnan(median_frequency):
            continue
        mean_midi = round(librosa.hz_to_midi(median_frequency))
        temp_note = Note(librosa.frames_to_time(start),librosa.frames_to_time(end),mean_midi)
        notes.append(temp_note)
    return notes



def main():
    INPUT = Path("data/raw/test.wav")
    print(sf.info(INPUT))
    OUTPUT_LEFT = Path("data/channels/left_channel.wav")
    OUTPUT_LEFT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT_RIGHT = Path("data/channels/right_channel.wav")
    OUTPUT_RIGHT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT_CENTER = Path("data/channels/center_channel.wav")
    OUTPUT_CENTER.parent.mkdir(parents = True,exist_ok=True)   
    y,sr = librosa.load(INPUT,duration=30,mono=False)
    data_left = np.column_stack((y[0], np.zeros_like(y[0])))
    sf.write(OUTPUT_LEFT, data_left, int(sr))
    data_right = np.column_stack((np.zeros_like(y[1]),y[1]))
    sf.write(OUTPUT_RIGHT,data_right,int(sr))
    data_center = (y[0]+y[1])/2 
    sf.write(OUTPUT_CENTER,data_center,int(sr))
    print(y[1]-y[0])

if __name__ == "__main__":
    main()
