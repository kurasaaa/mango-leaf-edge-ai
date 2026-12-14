# Keras vs TFLite comparison (test split)

Test images: 601. Deployed: **float16** -> `models/tflite/mango_leaf_mobilenetv2.tflite`.

Latency below was measured on the development machine (AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD (Windows) - NOT a Raspberry Pi), single image, 4 threads. Raspberry Pi latency must be measured with `tools/benchmark.py` on the Pi.

| variant | size (MB) | accuracy | macro F1 | agreement with Keras | max abs prob. diff | mean latency (ms) | median | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| keras | 24.48 | 0.9967 | 0.9967 | 1.0000 | 0.0000 | - | - | - |
| float32 | 8.93 | 0.9967 | 0.9967 | 1.0000 | 0.0000 | 4.8 | 4.7 | 5.6 |
| float16 | 4.53 | 0.9967 | 0.9967 | 1.0000 | 0.0242 | 4.9 | 4.8 | 5.6 |
| int8 | 2.74 | 0.9967 | 0.9967 | 1.0000 | 0.3372 | 2.7 | 2.6 | 3.4 |

The `.keras` file size includes optimizer-free weights and the graph; it is not a deployment format.
