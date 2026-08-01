# Live Proctoring System

A Python-based live proctoring monitor for webcam sessions.

## Detects

- Mobile phones
- Multiple people
- Phone proximity validated with hand tracking
- Voice activity / talking via microphone input
- Face visibility for the main candidate
- Event logging to `events.jsonl`
- Per-frame session logging to `frame_log.jsonl`
- Saved alert snapshots in `captures/`

## Requirements

- Python 3.10+
- Webcam
- Microphone

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

Optional flags:

- `--camera 0` to choose a different webcam
- `--confidence 0.4` to tune object detection sensitivity
- `--person-limit 1` to allow only one person in frame
- `--event-log events.jsonl` to change the log file
- `--frame-log frame_log.jsonl` to change the per-frame session log
- `--snapshot-dir captures` to change where alert images are saved

## Notes

- The phone and person detection use a pretrained YOLO model that downloads on first run.
- Phone alerts are only treated as cheating when a hand is near the phone, which reduces false alarms from phones on desks.
- Each frame is saved as a JSONL record, and alert frames are also saved as images.
- Talking detection is based on microphone voice activity, so the machine must have a working mic.
- Press `Q` to quit.
