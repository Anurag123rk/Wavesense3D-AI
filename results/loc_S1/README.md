# Real S1 results (within-session split)

- Data: `data/loc/S1.npz`, recorded 2026-12-07, 2 ESP32-S3 receivers (nodes 2, 3) + iPhone hotspot AP, 4 x 4 m test area inside an 11.5 x 8.5 x 3.4 m hall, 24 points (16 stand, 8 sit), 28 s dwell.
- Split: `tools/split_session.py` (first 60 % of each dwell train, last 40 % test, 3 s gap). Within-session, optimistic.
- Command: `python -m wavesense.loc.evaluate_loc --train data/loc/S1_train.npz --test data/loc/S1_test.npz --out results/loc_S1 --max-hold 1.0`
- These tables were produced on an x86 CPU. The Jetson Orin Nano run of the same command (torch 2.11, CUDA) gave
  LSTM 0.857 m / train 65.1 s / infer 29.2 ms, GRU 0.954 m / 27.6 s / 26.2 ms, 1D-CNN 0.608 m / 14.2 s / 4.7 ms.
