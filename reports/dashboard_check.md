# Dashboard check: PASS

Real server process (`python -m src.app`) exercised over HTTP. Startup 1.0 s; one capture->analyze request 232.8 ms on the development machine.

| check | result |
|---|---|
| server starts; /api/status | PASS |
| GET / | PASS |
| GET /history | PASS |
| GET /summary | PASS |
| GET /static/app.js | PASS |
| GET /static/style.css | PASS |
| live MJPEG feed (/video_feed) | PASS |
| snapshot JPEG | PASS |
| analyze without capture -> 400 with message | PASS |
| capture | PASS |
| captured preview | PASS |
| retake | PASS |
| analyze captured image | PASS |
| result has class/confidence/uncertainty/severity/explanation/timings | PASS |
| Grad-CAM explanation generated | PASS |
| saved explanation image served | PASS |
| saved original image served | PASS |
| saved segmentation image served | PASS |
| analyze uploaded image | PASS |
| corrupt upload -> 400 readable error | PASS |
| history lists both scans | PASS |
| scan detail from database | PASS |
| scan detail page | PASS |
| summary statistics | PASS |
| unknown scan -> 404 | PASS |
| wrong camera index: server still starts, error reported | PASS |
| wrong camera index: capture -> 503 'Camera unavailable...' | PASS |
| wrong camera index: page still loads | PASS |
| wrong camera index: upload analysis still works | PASS |

Physical USB webcam: **NOT TESTED - Raspberry Pi/webcam unavailable in current environment.** The camera path was exercised with the simulated camera source (sample images) and with an invalid camera index.
