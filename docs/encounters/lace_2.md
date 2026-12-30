# Lace 2

- **Model checkpoint:** [`Lace_2_78800.zip`](https://github.com/jimmie-jams/SilksongRL/releases/download/v1.2.0/Lace_2_78800.zip) ([v1.2.0 release](https://github.com/jimmie-jams/SilksongRL/releases/tag/v1.2.0))

The agent sees a 100×100 grayscale capture of the arena plus 30 numbers on Hornet and Lace, including which attack Lace is in and how far into it she is. It trained for 78,800 episodes (5,127 PPO updates), got its first kill at episode 41,929, and finished winning about 40% of training fights. In evaluation it won 10 of 22.

*(Clip: 1.5x speed, middle of the fight at 3x)*

https://github.com/user-attachments/assets/6bda9ae9-b2cc-46db-bca0-40f3d2e86221

## Training graphs

<img width="2100" alt="Lace 2 training" src="../../media/Lace%202/lace2_training.png" />

<img width="2100" alt="Lace 2 PPO updates" src="../../media/Lace%202/lace2_ppo_updates.png" />

## Running the checkpoint

Place the checkpoint in `python-client/models/Lace_2/` (e.g. `Lace_2_78800.zip`) and run:

```bash
python launch.py --boss Lace_2 --eval
```
