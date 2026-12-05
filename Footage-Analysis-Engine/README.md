# Footage Analysis Engine

The canonical attendance runners use YuNet face detection, SFace recognition,
and MiniFASNet anti-spoof checks. Run commands from this directory.

## Enrollment and attendance

Enroll through the webcam. Each successful enrollment saves a face image under
`data/students/<student_id>/` and regenerates the shared embedding archive:

```powershell
python src\attendance_deploy.py --enroll "student_001"
```

For manual enrollment, place one or more `.jpg`, `.jpeg`, or `.png` images
containing exactly one face in each `data/students/<student_id>/` directory,
then generate the archive:

```powershell
python src\create_embeddings.py
```

Run either attendance entry point after an archive exists:

```powershell
python src\attendance_deploy.py
python src\attendance_system.py
```

The runners read `data/embeddings.npz` and write one attendance record per
student per local day to `data/attendance.csv`. The archive contains SFace
vectors, student IDs, and relative source image paths. Re-run the generator
after manually changing enrollment images.

Models belong in `models/`; the `data/` directory contains generated and
user-provided enrollment/attendance data. `src/AttendenceProject.py` and the
other standalone scripts are legacy experiments, not attendance recorders.
