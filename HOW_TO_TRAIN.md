# HOW TO TRAIN

Here I will give an overview of how to actually run the training. This assumes you have followed the set up instructions in the README.


## START EVERYTHING

From `python-client`, one command starts the training server and the game:

```bash
python launch.py --boss Lace_1
```

`--boss` writes `TargetBoss` into the mod's config before launching, so you no longer need to edit
`silksongrl.cfg` by hand to change encounter. Accepted names are `Lace_1`, `Lace_2`,
`Savage_Beastfly` and `Karmelita` (spellings like `lace2` or `beastfly` work too).

The server has to be listening before the game starts, because the mod connects out to it and only
retries a few times. The launcher handles that ordering for you - it waits for the socket to bind
before starting the game.

To see what it would do without starting anything:

```bash
python launch.py --dry-run --boss Lace_2
```

```
[Launcher] Game:      /path/to/Hollow Knight Silksong (Windows build via Proton)
[Launcher] BepInEx:   found
[Launcher] Mod:       .../BepInEx/plugins/SilksongRL/SilksongRL.dll
[Launcher] Savestates: lace_1.json, lace_2.json
[Launcher] Encounter: Lace_1
[Launcher] Transport: socket_sync on localhost:8000
[Launcher] Would launch via: steam
[Launcher] Would set: TargetBoss=Lace_2
```

That also warns you if BepInEx, the mod, or the savestates are missing, which is usually the reason
a run does not start.

### Useful options

| Option | Effect |
|--------|--------|
| `--boss NAME` | Encounter to train on |
| `--eval` | Evaluation mode (inference only) for this launch; without it, training |
| `--step-interval S` | Seconds between RL steps |
| `--game-speed X` | Game speed while the agent plays, e.g. `2` for double speed |
| `--port N` | Server port, set on both sides |
| `--games N` | Start N games, all connecting to the one server (see below) |
| `--no-game` | Only run the server; start the game yourself |
| `--dry-run` | Report and exit |
| `--launch-mode` | `proton` or `direct`, if the automatic choice is wrong |
| `--check-proton` | Verify Proton works without starting the game |

The launcher needs to be told where Silksong is installed, the same way the mod project is told
through `<GameDir>` in `SilksongRL.csproj.user`. Copy the example and fill in `game_dir`:

```bash
cp server_config.json.example server_config.json
```

```json
{
    "game_dir": "/home/you/.steam/steam/steamapps/common/Hollow Knight Silksong",
    "autostart": true,

    "host": "localhost",
    "port": 8000
}
```

`server_config.json` is gitignored, so your paths and ports stay out of commits.

### Launching a Proton install

If your install runs under Proton, the launcher drives Proton itself, using the build that created
your prefix. Steam does not need to be open. You can check it without starting the game:

```bash
python launch.py --check-proton
# [Launcher] Proton chain: OK - Proton 9.0 (Beta) in .../compatdata/1030300
```

`--launch-mode direct` runs the executable instead, which is the default on Windows. If neither suits
your setup, `--no-game` runs just the server and you start the game however you like.

Under Proton the game's save data lives *inside the Wine prefix*, so both your save file and
DebugMod's savestates do too. `--compat-data-path` selects a different prefix.

### Running several games

`--games N` starts N games, one after another, all connecting to the one server. Under Proton two
games cannot share a Wine prefix (Proton only starts a game once everything else running in its
prefix has exited), so game 1 uses your usual prefix and every other game gets its own copy of it in
`python-client/instances/<n>/prefix`. Copies are made the first time, about 300 MB each, and only
while no game is running. Delete an instance's folder to reset it. Each game logs to
`python-client/instances/<n>/game.log`.

On Windows there are no prefixes. Silksong closes if another copy is already running, because its
`boot.config` (in `Hollow Knight Silksong_Data`) has a `single-instance=` line. The launcher takes that
line out while games 2 and up start, and puts it back once they are running. Unity only reads the file
as a game starts, so the running games are unaffected. If the launcher is killed in between, it puts
the file back the next time it runs. The original is kept next to it as
`boot.config.silksongrl-backup`.

On Windows BepInEx cannot feed its log into the game's, so the mod's lines are not in `game.log`. They
are in `BepInEx/LogOutput.log` in the game folder, with `LogOutput.log.1`, `.2` and so on for games
started while another was running.

All the games train the one model. Each update waits until every connected game has 2048 new
steps; a game that gets there first keeps playing, and its extra steps go into the next update.
Once a game has 4096 steps waiting, the update goes ahead without the games that are still short, so
a game that stopped (P pressed, a failed reset) or runs at a lower game speed does not hold up the rest.
Attempts are counted across all the games, so checkpoint names and saves work as with one game.

If you would rather start the game yourself, use `--no-game` and the launcher behaves as it used to -
just the server, waiting for the mod to connect. Autostart is something the launcher asks of the games
it starts, so a game you start yourself shows the menus: load a save and press P, or add
`-silksongrl-autostart` to the game's launch options.

Closing the game shuts the launcher down. Ctrl-C stops the server and leaves the game running, since
killing it mid-episode while the save file is being written is not worth the risk.

## START THE GAME

Once you start the game, you should see the BepInEx console also open alongside it. If everything so far has gone correctly,
top right should list the mods you have active and in the console you will be able to see whichever encounter you have initialized the system for.
The default starting encounter is Lace 1.

<img width="1627" height="920" alt="image" src="https://github.com/user-attachments/assets/b93667c3-0667-45de-b8fa-effa3ff2c473" />

<br>
<br>

With `autostart` on (the default), the game skips the intro and title screen and boots straight from
the encounter's savestate - you never open a save file. Training starts on its own. This only applies
to games the launcher starts: start the game from Steam and you get the normal menus.

Your save files are safe either way. Once SilksongRL has loaded a savestate, the game's in-memory state
is training state, so the mod stops the game saving until it closes rather than let an autosave write
that over a real save slot.

The DebugMod overlay looks like this (press F2 to toggle it). You do not need to set up masks or
equipment - the savestate already has ten masks and the right loadout.

<br>


<img width="1614" height="910" alt="image" src="https://github.com/user-attachments/assets/5e0f7e9b-39e0-43a4-97a6-18af922876d8" />

<br>
<br>

<img width="1617" height="914" alt="image" src="https://github.com/user-attachments/assets/f04117ca-20db-48b3-8bcc-10ae44b7bf26" />


## SAVESTATES

Episode resets load a savestate. SilksongRL ships its own, as JSON in a `savestates` folder that sits
next to `SilksongRL.dll`:

```
BepInEx/plugins/SilksongRL/SilksongRL.dll
BepInEx/plugins/SilksongRL/savestates/lace_1.json
```

These are separate from DebugMod's savestate slots, so your own savestates, quickslot and DebugMod
settings are never touched and you can keep using DebugMod normally while training runs.

There is nothing to set up by hand. You do **not** need to press "Read", bind Quickslot (Load) to F5,
or enable "Load Quickslot on Death" - the mod loads the savestate itself for agent deaths, wins and
stuck resets alike. On startup the console confirms which one it picked up:

```
[Info   : SilksongRL] [SaveStates] Hooked DebugMod savestate loader (version 1.1.2)
[Info   : SilksongRL] [RL] Resetting to "Lace_1_RL" from .../savestates/lace_1.json
```

If you see an error instead, training will refuse to start - episodes could never reset without a
savestate. The error says whether the file was missing or DebugMod's loader could not be reached. To
use a savestate from somewhere else, point `SavestateFile` in `BepInEx/config/silksongrl.cfg` at it.

## AND... TRAIN!

With `autostart` on there is nothing to press - the agent starts moving on its own. It's training now!
Wish it luck, because it's certainly going to need it.

Press F2 to close the DebugMod UI. This matters for encounters with visual observations, such as
Lace 2, where the UI would end up in what the agent sees.

With `"autostart": false`, load any save and press P. P arms the run: agent control starts once the
game is ready, so pressing it on a loading screen or during a cutscene is fine - it waits. Press P again
to stop.


## CHANGING ENCOUNTERS

Pass a different `--boss` to the launcher:

```bash
python launch.py --boss Savage_Beastfly
```

That writes `TargetBoss` into `BepInEx/config/silksongrl.cfg` for you. You can still edit that file
by hand if you prefer - the launcher only touches the settings you pass it on the command line, and
leaves the rest of the file, comments included, alone.


### NOTES:

- The game starts muted. For sound, set `Mute = false` under `[Training]` in `BepInEx/config/silksongrl.cfg`.

- While the agent plays, its actions show along the top of the screen, right of Hornet's health, as the output nodes of a network: a group of nodes per choice it makes (move, look, jump, attack/bind, dash), with the chosen ones lit. Doing nothing has no node, so it leaves its group dark. The agent never sees them, since they are drawn after the screen capture. To hide them, set `ShowActions = false` under `[Display]` in `silksongrl.cfg`. The icons are `unity-mod/SilksongRL/Icons/*.png`, built into the DLL: white shapes on a transparent background, tinted dark when drawn, so you can swap in your own.

- The boss's health shows as a bar along the bottom of the screen, with recent damage as a pale chunk that drains away. The agent never sees it either. To hide it, set `ShowBossHealth = false` under `[Display]` in `silksongrl.cfg`.

- To train faster, raise the game speed with `--game-speed` (or `GameSpeed` under `[Training]` in `silksongrl.cfg`). It is applied when the agent takes control, through DebugMod's Timescale, so every game runs at the same speed and DebugMod's panel still shows it. Steps are counted in game time, so the agent acts just as often in game time at any speed. The ping counter is in game time too, and it only times half of each step (getting the action; sending the previous step takes about as long). When a step's action is late, the game pauses until it arrives, so if the ping sits around half the step interval (50 ms by default) during fights, the games keep pausing and a higher speed gains nothing. Brief spikes when Hornet dies or respawns are expected. Every game also pauses while the model updates.

- If you want to load saved model weights, put the checkpoint in `python-client/models/<boss>/`, named `<boss>_<attempts>.zip`, where `<boss>` is what you pass to `--boss` (e.g. `models/Lace_1/Lace_1_2400.zip`). Copy the `.json` of the same name along with it, if there is one: it holds the training stats (attempts, reward history). If there are several checkpoints, the one with the most attempts is loaded. Each new save replaces the previous checkpoint, except every 1000 attempts (`Lace_1_1000.zip`, `Lace_1_2000.zip`, ...), which are kept.

- As this system runs in real time rather than assuming full control of the game, there will be slight deviations in the latency with which things run on different machines. This shouldn't cause too big of an issue. That being said, performance may degrade slightly if we try a model that is used to a certain amount of ms on an environment with less or more.

- To play, the agent relies on key presses. This means that if you don't have the default key bindings, it will be pressing the wrong buttons.

- To work out a boss's attacks (for a new encounter, say), set `LogBossStates = true` under `[Debug]` in `BepInEx/config/silksongrl.cfg`. Every state change of the boss's PlayMaker FSMs, and every animation it plays, then goes to the game's log (`python-client/instances/<n>/game.log`, or `BepInEx/LogOutput.log` on Windows) as `[BossStates]` lines, with the boss's HP and how long each state lasted. Play the fight yourself with the agent off (P) and DebugMod's invincibility on to see every phase.

- For encounters that have a visual observation, your resolution and video settings matter. On a different aspect ratio or with more/less particles, shadows etc. the agent's input will not be the same. I'm not quite sure how catastrophic this would be for performance but it will most definitely have an effect. 
