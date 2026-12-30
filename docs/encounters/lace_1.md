# Lace 1

- **Video:** [YouTube](https://www.youtube.com/watch?v=TSNdgidVWeY)
- **Model checkpoint:** [Google Drive](https://drive.google.com/drive/folders/1cKgxRb4KAvJV66gcvnV-Ai7aePXuyngR?usp=sharing)
- **Observation:** Vector-only (21 values: Hornet & Lace positions, velocities, health, plus Lace's current attack category)
- **Actions:** Basic (move, jump, attack, dash)

<img width="1920" height="1080" alt="Lace 1 thumbnail" src="https://github.com/user-attachments/assets/5babba46-4ce9-4d57-9888-58e99de16125" />

## Running the checkpoint

Place the downloaded checkpoint in `python-client/models/Lace_1/` (named `Lace_1_<attempts>.zip`) and run:

```bash
python launch.py --boss Lace_1 --eval
```
