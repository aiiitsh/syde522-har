# Tools

Scripts that produced the submission extras. They were run on Linux with Chrome, Playwright,
ffmpeg and TeX Live; paths inside point to the working folders used at the time.

* `video/music2.py`: synthesizes the original piano-and-pad background track (no samples).
* `video/make_stream.py`, `video/shoot.py`: replay a test person's sensor data into the app and take screenshots.
* `video/render.py`: draws every animated scene, burns in the subtitles, writes the `.srt` and the 1080p MP4.
* `bonus/make_bonus.py`: builds the bonus PDF from the screenshots.
* `notebooks_to_pdf.py`: turns the executed notebooks into one PDF with a cover page.

Voice-over (Dec 20): the recorded narration was cleaned and mixed with ffmpeg:
`highpass=80, afftdn, light EQ, deesser, acompressor, agate, loudnorm I=-16`, then mixed over the music,
which is ducked under the voice with `sidechaincompress` (result about -17 LUFS).
