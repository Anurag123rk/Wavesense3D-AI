# Real H1 results (home room, within-session split)

- Data: `data/loc/H1.npz`, 2 ESP32-S3 receivers (nodes 1, 2) + iPhone hotspot AP, 3.2 x 3.2 m room, 12 points (9 stand, 3 sit), 28 s dwell, ~60-96 frames/s per node.
- Split: `tools/split_session.py` (first 60 % of each dwell train, last 40 % test, 3 s gap). Within-session, optimistic.
- Command: `python -m wavesense.loc.evaluate_loc --train data/loc/H1_train.npz --test data/loc/H1_test.npz --out results/loc_H1 --max-hold 1.0 --holdout-every 4` (x86 CPU).
