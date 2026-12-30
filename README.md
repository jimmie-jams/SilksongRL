# SilksongRL

Reinforcement learning system for training AI agents to play Hollow Knight: Silksong boss encounters.

## Encounters

https://github.com/user-attachments/assets/27f0056e-22be-48bb-b993-6b99bd37e6fb

[**Full video on Karmelita!**](https://www.youtube.com/watch?v=JXNFkNqC2L4)

- ✅ [**Lace 1**](docs/encounters/lace_1.md) 
- ✅ [**Lace 2**](docs/encounters/lace_2.md)
- ✅ [**Skarrsinger Karmelita**](docs/encounters/karmelita.md)
- 🔲 **Savage Beastfly**

## Overview

This project combines a Unity mod with a Python-based RL training pipeline to teach agents how to fight bosses using PPO (Proximal Policy Optimization).

**Components:**
- **`unity-mod/`** — BepInEx mod that hooks into Silksong, captures game state/frames, and executes agent actions
- **`python-client/`** — Socket server that runs PPO training and serves action predictions
- **`savestates/`** — The savestates each encounter resets to

### Architecture

1. Game state (vector and/or pre-UI screen captures) is sent from Unity to the Python server
2. The model predicts actions based on the current observation
3. Actions are executed in-game and rewards are calculated
4. Transitions are collected across one or more game instances for PPO updates

## Setup

### Prerequisites

- **Hollow Knight: Silksong**
- **BepInEx 5.4.x** in your Silksong directory ([Thunderstore](https://thunderstore.io/c/hollow-knight-silksong/p/BepInEx/BepInExPack_Silksong/))
- **Debug Mod** in your BepInEx plugins folder ([GitHub](https://github.com/hk-speedrunning/Silksong.DebugMod)) — note that newer DebugMod builds also require `Silksong.ModList`
- **Python 3.11**

*(Optional, only if building the mod from source)*: **.NET Framework 4.7.2** and an MSBuild-compatible toolchain (e.g. Visual Studio).

### 1. Install the Unity Mod

Download the latest release zip and extract it into your game's `BepInEx/plugins/` folder so `SilksongRL.dll` and the `savestates/` folder sit side by side:

```
BepInEx/plugins/SilksongRL/SilksongRL.dll
BepInEx/plugins/SilksongRL/savestates/lace_1.json
BepInEx/plugins/SilksongRL/savestates/lace_2.json
BepInEx/plugins/SilksongRL/savestates/karmelita.json
```

<details>
<summary>Building the mod from source (optional)</summary>

1. Configure your game directory:
   ```bash
   cd unity-mod/SilksongRL

   # PowerShell/Unix:
   cp SilksongRL.csproj.user.example SilksongRL.csproj.user
   # CMD:
   copy SilksongRL.csproj.user.example SilksongRL.csproj.user
   ```

2. Edit `SilksongRL.csproj.user` and set `<GameDir>` to your Silksong install path:
   ```xml
   <GameDir>YOUR_PATH_HERE\Hollow Knight Silksong</GameDir>
   ```
   Examples:
   - Steam (Windows): `C:\Program Files (x86)\Steam\steamapps\common\Hollow Knight Silksong`
   - Steam (custom drive): `D:\Steam\steamapps\common\Hollow Knight Silksong`
   - GOG: `C:\GOG Games\Hollow Knight Silksong`
   - Epic Games: `C:\Program Files\Epic Games\Hollow Knight Silksong`

3. Open `unity-mod/SilksongRL.sln` in Visual Studio and build (`Ctrl+Shift+B`), then copy `SilksongRL.dll` from `bin/Debug/` (or `bin/Release/`) and `savestates/` into `BepInEx/plugins/SilksongRL/`.

</details>

### 2. Set Up the Python Client

1. **Navigate to `python-client/` and create a virtual environment:**
   ```bash
   cd python-client
   python -m venv venv
   venv\Scripts\activate   # Unix: source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   **GPU note (Windows):** `pip install torch` pulls the CPU-only build by default on Windows. That is fine for vector-only encounters like `Lace_1` (which run on CPU anyway), but visual/hybrid encounters (`Lace_2`, `Savage_Beastfly`, `Karmelita`) train much faster on a GPU. If you have an NVIDIA GPU, install a CUDA-enabled PyTorch build from https://pytorch.org/get-started/locally/ before running `pip install -r requirements.txt` (or reinstall `torch` with `--index-url https://download.pytorch.org/whl/cu124`, matching your CUDA driver version). Verify with:
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

3. **Create your config:**
   ```bash
   cp server_config.json.example server_config.json
   ```
   Set `game_dir` to your Silksong install directory (on Windows, use forward slashes like `"C:/Program Files (x86)/Steam/steamapps/common/Hollow Knight Silksong"` or escaped backslashes `\\`). `server_config.json` is gitignored.

### 3. Run

**Train from scratch (or resume the latest checkpoint):**
```bash
python launch.py --boss Lace_1
```

**Watch a pre-trained checkpoint (evaluation mode, no training):**
Put the checkpoint in `python-client/models/<boss>/` (named `<boss>_<attempts>.zip`, e.g. `models/Karmelita/Karmelita_318900.zip`) and pass `--eval`:
```bash
python launch.py --boss Karmelita --eval
```

The launcher configures the mod for the selected encounter, starts the server, and launches the game in the right order. Use `--dry-run` to check what it found without starting anything, or `--no-game` to start only the server.

For multi-instance training, game speed, overlays, and troubleshooting, see [HOW_TO_TRAIN.md](HOW_TO_TRAIN.md).

## Future plans

- **Savage Beastfly overhaul**: Savage Beastfly has summons that are not explicitly accounted for in either the state or reward definition. The visual observation can see them, but reward should also be given for hitting/killing them.

- **Configurable key bindings**: The agent plays by pressing default keybinds. Either key bindings should be configurable in `silksongrl.cfg` or automatically detected from the player's settings.

- **More bosses**: Adding new bosses means implementing `IBossEncounter` (see [PR #2](https://github.com/jimmie-jams/SilksongRL/pull/2) for an example). Set `LogBossStates = true` in `silksongrl.cfg` and play the fight to log every boss FSM state change (see [HOW_TO_TRAIN.md](HOW_TO_TRAIN.md)).


- **More algorithms**: Not high priority for now, but trying other RL algorithms besides PPO would be interesting.

## Credits

The bind icon in the action overlay: <a href="https://www.flaticon.com/free-icons/spool-of-thread" title="spool of thread icons">Spool of thread icons created by edt.im - Flaticon</a>
