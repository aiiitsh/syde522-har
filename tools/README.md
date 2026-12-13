# Tools

Scripts that produced the submission extras. They were run once on a Linux machine with Chrome,
Playwright, ffmpeg and LibreOffice; paths inside point to that machine's working folders.

* `video/music.py`: synthesizes the original ambient background track.
* `video/make_stream.py`, `video/shoot.py`: replay test-person sensor data into the app and take screenshots.
* `video/make_video.py`: builds the video slides, burned-in subtitles, the `.srt` file and the final MP4.
* `bonus/make_bonus.py`: builds the bonus PDF from the screenshots.
* `notebooks_to_pdf.py`: turns the executed notebooks into one PDF.
