# Raspberry Pi deployment check - sock

2026-10-01T13:18:34 - **Raspberry Pi 4 Model B Rev 1.5**; Linux-6.12.75+rpt-rpi-v8-aarch64-with-glibc2.41; Python 3.13.5; ai-edge-litert 2.2.0.

| check | result | detail |
|---|---|---|
| USB webcam | **PASS** | USB webcam index 0; live snapshot through the running dashboard (camera held by the server) |
| Dashboard (HTTP on localhost:5000) | **PASS** | 7/7 routes |
| Power / throttling | **WARNING** | 0x50000 under-voltage has occurred since boot, throttling has occurred; temperature 48.2'C |

Under-voltage/throttling was recorded: use the official 5 V / 3 A (Pi 4) supply; benchmark numbers taken while throttled may be slower than the hardware's real capability.
