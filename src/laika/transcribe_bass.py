import librosa
import numpy
import pretty_midi
import music21
from pathlib import Path
from dataclasses import dataclass
from scipy import signal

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
    INPUT = Path("data/stems/htdemucs_6s/reference/bass.wav")
    OUTPUT_MIDI = Path("data/midi/bass.mid")
    OUTPUT_MIDI.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT_SCORE = Path("data/scores/bass.musicxml")
    OUTPUT_SCORE.parent.mkdir(parents=True,exist_ok=True)
    y,sr = librosa.load(INPUT,duration=30)
    sos = signal.butter(5,250,'lowpass',fs=sr,output="sos")
    y_low_frequency = signal.sosfiltfilt(sos,y)
    f0,voiced,_=librosa.pyin(y=y,fmin=float(librosa.note_to_hz("E1")),fmax=float(librosa.note_to_hz("G3")))
    onsets = librosa.onset.onset_detect(y=y_low_frequency)
    onsets = numpy.concatenate([[0],onsets,[len(f0)-1]])
    notes = create_notes(f0,onsets)
    tempo,_ = librosa.beat.beat_track(y=y)
    bpm = numpy.asarray(tempo).item()
    bass_midi = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    bass_program = pretty_midi.instrument_name_to_program("Electric Bass (finger)")
    bass = pretty_midi.Instrument(program=bass_program)
    for i in range(len(notes)):
        bass.notes.append(pretty_midi.Note(velocity = 100,pitch=notes[i].pitch,start=notes[i].start,end=notes[i].end))
    bass_midi.instruments.append(bass)
    bass_midi.write(OUTPUT_MIDI)
    music21.converter.parse(OUTPUT_MIDI).write("musicxml",OUTPUT_SCORE)

if __name__ == "__main__":
    main()
