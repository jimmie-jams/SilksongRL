# Skarrsinger Karmelita

- **Model checkpoint:** [`Karmelita_318900.zip`](https://github.com/jimmie-jams/SilksongRL/releases/download/v1.2.0/Karmelita_318900.zip) ([v1.2.0 release](https://github.com/jimmie-jams/SilksongRL/releases/tag/v1.2.0))

The actor sees only a 4-frame stack of 100×100 grayscale captures of the arena plus 3 numbers (Hornet's health, Hornet's silk, and Karmelita's health), encoded with an IMPALA-style residual CNN with CoordConv channels. During training, an asymmetric critic also sees the full 30-value game state (positions, velocities, and Karmelita's current attack and timing) to speed up value learning without leaking privileged state to the policy. Actions include directional look (for up-slashes and pogos) and Bind (healing).

It trained for 318,900 episodes (26,290 PPO updates), got its first kill at episode 88,389 (53,165 total kills), and finished winning about 58% of training fights. In deterministic evaluation (`--eval`) it won 67 of 105 (63.8%).

<!-- Paste GitHub video URL on its own line below -->

## Training graphs

<img width="2100" alt="Karmelita training" src="../../media/Karmelita/karmelita_training.png" />

<img width="2100" alt="Karmelita PPO updates" src="../../media/Karmelita/karmelita_ppo_updates.png" />

## Running the checkpoint

Place the checkpoint in `python-client/models/Karmelita/` (e.g. `Karmelita_318900.zip`) and run:

```bash
python launch.py --boss Karmelita --eval
```
