# Real-song evaluation harness

This directory is the original research harness that measures word-start error
in milliseconds on genuine singing. It is **not** part of the service, is not
imported by the backend, and is excluded from the container image and from the
CI lint gate.

Nothing here ships media. The harness needs two files that are deliberately not
in the repository:

```text
backend/eval/real_song/<song>.mp3    # a recording you are allowed to use
backend/eval/real_song/lyrics.txt    # the lyric text of that recording
```

`common.py` hardcodes the path of the song it was written against, so edit
`REAL_AUDIO` there for your own file. Both paths are gitignored: the audio is
media, and the lyric text is third-party copyrighted content that must not be
redistributed.

Generated artefacts are also gitignored and can be regenerated at any time:

- `backend/eval/.cache/` — synthesised stems and cases;
- `backend/eval/results.jsonl` — one appended benchmark row per run.

## Running

The harness needs the model stack (`torch`, `librosa`, `espeak-ng` for synthetic
cases), which is why it is excluded from the offline test suite.

```bash
cd backend
uv run python eval/synth_bench.py    # synthetic bench (no real song needed)
uv run python eval/run.py --tag baseline   # appends a row to results.jsonl
uv run python eval/perturb.py --pipeline   # splice-invariance on the real song
```

The supported, offline, reproducible verification path for the service itself is
the pytest suite in `backend/` (see the repository README); treat this harness
as evidence gathering for alignment-quality experiments, not as a CI gate.
