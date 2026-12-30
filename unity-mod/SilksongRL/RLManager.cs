using BepInEx;
using BepInEx.Configuration;
using HarmonyLib;
using UnityEngine;
using System;
using System.Threading.Tasks;
using HutongGames.PlayMaker.Actions;
using UnityEngine.SceneManagement;

namespace SilksongRL
{
    [BepInPlugin("silksongrl", "SilksongRL", "1.0.0")]
    // Soft dependency so BepInEx loads DebugMod before us and its savestate API is ready by the
    // time DebugModSaveStates.Initialize() runs. Soft rather than hard so the plugin still loads
    // and can report the problem itself, rather than being silently skipped by the chainloader.
    [BepInDependency(DebugModSaveStates.DebugModGuid, BepInDependency.DependencyFlags.SoftDependency)]
    public class RLManager : BaseUnityPlugin
    {
        // Config entries
        private ConfigEntry<string> configHost;
        private ConfigEntry<int> configPort;
        private ConfigEntry<string> configTargetBoss;
        private ConfigEntry<float> configStepInterval;
        private ConfigEntry<bool> configEvalMode;
        private ConfigEntry<string> configSavestateFile;
        private ConfigEntry<float> configGameSpeed;

        public static bool isAgentControlEnabled = false;

        /// <summary>
        /// True only when we have a parsed savestate and can reset with it. LethalDamagePatch and
        /// TrainingEpisodeManager both gate on this, so they can never disagree about who is
        /// responsible for resets - cancelling killing blows without a way to reset would leave the
        /// hero unkillable and the episode stuck.
        /// </summary>
        public static bool saveStateResetsActive = false;
        private bool isInEval;

        // Hero and Boss references (tracked via Harmony patches)
        public static HeroController Hero { get; private set; }
        public static HealthManager Boss { get; private set; }
        
        // Static logger reference for use in Harmony patches and other classes
        public static BepInEx.Logging.ManualLogSource StaticLogger;

        private SocketClient client;
        private float stepInterval;

        private static IBossEncounter currentEncounter;
        
        public static ActionSpaceType CurrentActionSpaceType => 
            currentEncounter?.GetActionSpaceType() ?? ActionSpaceType.Basic;

        public static float BossMaxHP => currentEncounter?.GetMaxHP() ?? 0f;
        
        private TrainingEpisodeManager episodeManager;
        private EncounterSaveState encounterSaveState;

        private float[] previousObservations;
        private bool hasPreviousStep = false;
        private bool pendingDoneTransition = false; // Set when episode ends, cleared after storing final transition
        private int whoDied = -1; // 0: Hornet, 1: Boss (same use as above ^^^)
        private bool showAgentView;

        private bool isProcessingStep = false;

        public static Action currentAction = new Action();

        private double lastStepTime = 0.0;

        // Holds the game still while a step is late, e.g. while the server trains
        private TimeManager.TimeControlInstance serverPause;
        private float serverPauseStartReal;

        // A pause this long is the server training, which is several times slower while every
        // game keeps rendering flat out. Idle each frame until it ends.
        private const float IdleAfterPausedSeconds = 0.25f;
        private const int IdleFrameMs = 50;

        // Per-episode step accounting, logged when the episode ends
        private int stepsDue, transitionsSent, stepsTimed, framesRendered;
        private double stepMsTotal;
        private float pausedReal;
        private float episodeStartReal, resetStartReal = -1f;
        private double episodeStartGame;

        // How the episode that just ended went, sent along with its final transition
        private int episodeEndBossHp;
        private float episodeEndSeconds;

        // Real seconds to hold after a win before resetting, so the kill plays out at any game speed
        private const float WinPauseSeconds = 5.5f;
        private float winTime = float.NegativeInfinity;
        private bool hasActed; // this episode, in training or eval

        // P, or AutoStart, arms the run; agent control switches on once the game has been ready for
        // ReadySeconds. Enabling it any earlier - during the intro, say - makes the first reset load a
        // savestate before the HUD exists, which DebugMod cannot survive.
        private const float ReadySeconds = 0.5f;
        private const float WaitingLogIntervalSeconds = 10f;
        private bool isArmed = false;
        private float readySince = -1f;
        private float lastWaitingLogTime = 0f;

        private void Awake()
        {
            StaticLogger = Logger;
            StaticLogger.LogInfo("SilksongRL Mod loaded.");

            SceneManager.sceneLoaded += OnSceneLoaded;

            configHost = Config.Bind("Connection", "Host", "localhost", 
                "Server hostname to connect to");
            configPort = Config.Bind("Connection", "Port", 8000, 
                "Server port to connect to");
            configTargetBoss = Config.Bind("Training", "TargetBoss", "Lace_1",
                "Target boss encounter (e.g., Lace_1)");
            configStepInterval = Config.Bind("Training", "StepInterval", 0.1f,
                "Time interval between RL steps in seconds");
            configEvalMode = Config.Bind("Training", "EvalMode", false,
                "If true, runs in evaluation mode (no training, just inference)");
            configSavestateFile = Config.Bind("Training", "SavestateFile", "",
                "Savestate to reset to. Either a file name inside the \"savestates\" folder next to " +
                "SilksongRL.dll, or an absolute path. Empty uses the file the selected encounter asks for.");
            AutoStart.Enabled = Array.IndexOf(Environment.GetCommandLineArgs(), AutoStart.Argument) >= 0;
            configGameSpeed = Config.Bind("Training", "GameSpeed", 1f,
                new ConfigDescription("Game speed once the agent takes control, e.g. 2 for double speed. " +
                    "Set through DebugMod's Timescale, which still shows it and can change it.",
                    new AcceptableValueRange<float>(0.1f, 10f)));

            // Unity's own volume, so the game's audio settings stay as they are
            if (Config.Bind("Training", "Mute", true,
                    "If true, the game starts muted. With several games running at once you would hear all of them.").Value)
                AudioListener.volume = 0f;

            if (Config.Bind("Debug", "LogBossStates", false,
                    "If true, log every state change of the boss's PlayMaker FSMs and every animation it " +
                    "plays, for working out a boss's attacks.").Value)
                gameObject.AddComponent<BossStateLogger>();

            if (Config.Bind("Display", "ShowActions", true,
                    "If true, show the agent's actions as lit nodes along the top, right of Hornet's health. " +
                    "The agent never sees them: they are drawn after the screen capture.").Value)
                gameObject.AddComponent<ActionOverlay>();

            var healthBar = gameObject.AddComponent<BossHealthBar>();
            healthBar.Initialize(configTargetBoss.Value);
            healthBar.Visible = Config.Bind("Display", "ShowBossHealth", true,
                "If true, the boss's health starts shown as a bar along the bottom of the screen. H shows or hides it. " +
                "The agent never sees it: it is drawn after the screen capture.").Value;

            if (Config.Bind("Display", "ShowFightCount", true,
                    "If true, show kills and deaths under Hornet's health: FightCountKills and FightCountDeaths " +
                    "plus those since the game started. The agent never sees them: they are drawn after the screen capture.").Value)
                gameObject.AddComponent<FightCounter>().Initialize(
                    Config.Bind("Display", "FightCountKills", 0, "Kills the counter starts from, e.g. a checkpoint's training total.").Value,
                    Config.Bind("Display", "FightCountDeaths", 0, "Deaths the counter starts from.").Value);

            showAgentView = Config.Bind("Display", "ShowAgentView", false,
                "If true, open the preview of what the agent sees (top right) when the agent takes control, " +
                "as pressing L then F9 does.").Value;

            stepInterval = configStepInterval.Value;
            isInEval = configEvalMode.Value;
            
            var harmony = new Harmony("silksongrl");
            harmony.PatchAll();
            
            SocketConfig socketConfig = new SocketConfig
            {
                Host = configHost.Value,
                Port = configPort.Value,
                Timeout = 10f,
                MaxReconnectAttempts = 5,
                ReconnectDelay = 1f
            };
            client = new SocketClient(socketConfig);
            StaticLogger.LogInfo($"[RL] Connecting to {configHost.Value}:{configPort.Value}");
        }

        private void OnSceneLoaded(Scene scene, LoadSceneMode mode)
        {
            RLManager.StaticLogger?.LogInfo($"[ScreenCapture] Scene loaded: {scene.name}");

            if (scene.name == "Pre_Menu_Loader" || scene.name == "Pre_Menu_Intro") return;

            // Initialize encounter based on config
            currentEncounter = CreateEncounter(configTargetBoss.Value);
            if (currentEncounter == null)
            {
                StaticLogger.LogError($"[RL] Unknown boss encounter: {configTargetBoss.Value}");
                return;
            }

            SetUpSaveStateResets();

            episodeManager = new TrainingEpisodeManager(currentEncounter, encounterSaveState, configGameSpeed.Value);
            episodeManager.OnResetComplete = ResetRL;
            episodeManager.OnResetFailed = StopOnResetFailure;

            StaticLogger.LogInfo($"[RL] Initialized with encounter: {currentEncounter.GetEncounterName()}");
            StaticLogger.LogInfo($"[RL] Observation size: {currentEncounter.GetObservationSize()}");
            StaticLogger.LogInfo($"[RL] Action space: {CurrentActionSpaceType} ({ActionManager.GetActionSpaceShape(CurrentActionSpaceType).Length} actions)");
            StaticLogger.LogInfo($"[RL] Mode: {(isInEval ? "Evaluation" : "Training")}");
            
            _ = InitializeClientAsync();

            if (AutoStart.Enabled)
            {
                if (saveStateResetsActive)
                    StartCoroutine(AutoStart.ContinueFromSavestate(encounterSaveState, () => Arm("autostart")));
                else
                    StaticLogger.LogError("[AutoStart] Not starting automatically: there is no savestate to start from.");
            }

            SceneManager.sceneLoaded -= OnSceneLoaded;
        }

        /// <summary>
        /// Loads SilksongRL's own savestate for this encounter, so resets never touch DebugMod's
        /// savestates, quickslot or settings.
        ///
        /// Without a savestate there is no way to reset between episodes, so this is required:
        /// agent control refuses to turn on until it succeeds.
        /// </summary>
        private void SetUpSaveStateResets()
        {
            DebugModSaveStates.Initialize();

            encounterSaveState = new EncounterSaveState();

            if (!DebugModSaveStates.IsAvailable)
            {
                StaticLogger.LogError("[RL] Training is unavailable without DebugMod's savestate loader.");
                return;
            }

            if (encounterSaveState.TryLoadFromDisk(currentEncounter, configSavestateFile.Value))
            {
                saveStateResetsActive = true;
                StaticLogger.LogInfo(
                    $"[RL] Resetting to \"{encounterSaveState.StateName}\" from {encounterSaveState.SourcePath}");
            }
            else
            {
                StaticLogger.LogError(
                    "[RL] Training is unavailable without a savestate to reset to. See the error above.");
            }
        }

        private IBossEncounter CreateEncounter(string bossName)
        {
            switch (bossName)
            {
                case "Lace_1":
                    return new LaceEncounter();
                case "Lace_2":
                    return new LaceSecondEncounter();
                case "Savage_Beastfly":
                    return new SavageBeastflyEncounter();
                case "Karmelita":
                    return new KarmelitaEncounter();
                default:
                    return null;
            }
        }

        private void OnDestroy()
        {
            currentEncounter?.GetScreenCapture()?.Dispose();
            client?.Disconnect();
            StaticLogger.LogInfo("[RL] Client disconnected");
        }

        private async Task InitializeClientAsync()
        {
            try
            {
                // Connect first (no-op for HTTP, establishes connection for sockets)
                bool connected = await client.ConnectAsync();
                if (!connected)
                {
                    StaticLogger.LogError("[RL] Failed to connect to server!");
                    return;
                }

                // The TargetBoss name (Lace_1), not the in-game one: the server names models after it
                string bossName = configTargetBoss.Value;
                int obsSize = currentEncounter.GetObservationSize();
                int[] actionSpaceShape = ActionManager.GetActionSpaceShape(CurrentActionSpaceType);
                ObservationType obsType = currentEncounter.GetObservationType();
                int vectorObsSize = currentEncounter.GetVectorObservationSize();
                var (visualWidth, visualHeight, visualFrames) = currentEncounter.GetVisualObservationSize();
                
                StaticLogger.LogInfo($"[RL] Initializing client for boss: {bossName}");
                StaticLogger.LogInfo($"[RL]   Observation size: {obsSize}, type: {obsType}, vector size: {vectorObsSize}");
                if (obsType != ObservationType.Vector)
                    StaticLogger.LogInfo($"[RL]   Visual size: {visualWidth}x{visualHeight}, {visualFrames} frame(s)");
                
                var response = await client.InitializeAsync(bossName, obsSize, actionSpaceShape, obsType, vectorObsSize, visualWidth, visualHeight, visualFrames);
                
                if (response != null && response.initialized)
                {
                    StaticLogger.LogInfo($"[RL] Client initialized successfully. Checkpoint loaded: {response.checkpoint_loaded}");
                }
                else
                {
                    StaticLogger.LogError("[RL] Client initialization failed!");
                }
            }
            catch (Exception e)
            {
                StaticLogger.LogError($"[RL] Error initializing client: {e.Message}");
            }
        }

        private void Update()
        {
            // Toggle control when pressing P
            if (Input.GetKeyDown(KeyCode.P))
            {
                if (isAgentControlEnabled || isArmed)
                    Disarm("P pressed");
                else
                    Arm("P pressed");
            }

            if (isArmed)
                UpdateArming();

            if (serverPause != null && (!isProcessingStep || !isAgentControlEnabled))
            {
                serverPause.Release();
                serverPause = null;
                pausedReal += Time.realtimeSinceStartup - serverPauseStartReal;
            }
            else if (serverPause != null && Time.realtimeSinceStartup - serverPauseStartReal > IdleAfterPausedSeconds)
            {
                System.Threading.Thread.Sleep(IdleFrameMs);
            }

            // Inputs are read and the screen captured once per rendered frame, so fewer than one
            // frame per step means steps share them. Counted while the fight runs.
            if (isAgentControlEnabled && serverPause == null &&
                episodeManager?.CurrentState == TrainingEpisodeManager.EpisodeState.Training)
                framesRendered++;

            // Toggle the screen capture test tool (and log resolution diagnostics) when pressing L
            if (Input.GetKeyDown(KeyCode.L))
            {
                var captureTest = GetComponent<ScreenCaptureTest>();
                if (captureTest != null)
                {
                    Destroy(captureTest);
                }
                else
                {
                    gameObject.AddComponent<ScreenCaptureTest>().Initialize(currentEncounter?.GetScreenCapture());
                    ResolutionDiagnostics.LogResolutionInfo(StaticLogger);
                    ResolutionDiagnostics.CheckForPotentialIssues(StaticLogger);
                }
            }
        }

        private GUIStyle pingStyle;
        
        private void OnGUI()
        {
            if (client == null) return;
            
            if (pingStyle == null)
            {
                pingStyle = new GUIStyle(GUI.skin.label);
                pingStyle.normal.textColor = Color.white;
            }
            
            float ping = client.lastPingMs;
            string pingText = $"{ping:F0} ms";
            
            float padding = 10f;
            float width = 40f;
            float height = 25f;
            Rect rect = new Rect(Screen.width - width - padding, padding, width, height);
            
            GUI.color = Color.black;
            GUI.Label(new Rect(rect.x + 1, rect.y + 1, rect.width, rect.height), pingText, pingStyle);
            
            GUI.color = Color.white;
            GUI.Label(rect, pingText, pingStyle);
        }

        private void FixedUpdate()
        {

            if (!isAgentControlEnabled)
            {
                currentAction = new Action();
                return;
            }

            // Ensure currentAction is never null
            if (currentAction == null)
            {
                currentAction = new Action();
            }

            // Update episode state (death detection, etc.)
            var previousState = episodeManager.CurrentState;
            episodeManager.UpdateEpisodeState(Hero, Boss);
            
            // If we just transitioned to a death state, mark that we need to store a done transition.
            //
            // hasPreviousStep gates this: the flag is only meaningful if there is a previous step to
            // attach it to. Enabling agent control outside the arena ends an "episode" immediately
            // (Boss is null, so UpdateEpisodeState reports BossDead) and resets us into the fight,
            // but nothing has been stepped yet. Without this guard the flag would survive the reset
            // and mark the first real transition of the run done=true with a boss-kill reward.
            bool episodeEnded = previousState == TrainingEpisodeManager.EpisodeState.Training &&
                (episodeManager.CurrentState == TrainingEpisodeManager.EpisodeState.HeroDead ||
                 episodeManager.CurrentState == TrainingEpisodeManager.EpisodeState.BossDead ||
                 episodeManager.CurrentState == TrainingEpisodeManager.EpisodeState.HeroStuck);
            bool bossDied = episodeManager.CurrentState == TrainingEpisodeManager.EpisodeState.BossDead;
            if (episodeEnded && hasPreviousStep)
            {
                pendingDoneTransition = true;
                // HeroDead or HeroStuck = hero died (0), BossDead = boss died (1)
                whoDied = bossDied ? 1 : 0;
                StaticLogger.LogInfo($"[RL] Episode ended - will store final transition with done=true");
            }
            // Eval has no previous step to store, but its episodes are logged all the same
            if (episodeEnded && hasActed)
            {
                RecordEpisodeEnd(bossDied);
                FightCounter.Record(episodeManager.CurrentState);
            }

            // A win. Starting outside the arena also reads as BossDead, but before any action.
            if (hasActed &&
                previousState == TrainingEpisodeManager.EpisodeState.Training &&
                episodeManager.CurrentState == TrainingEpisodeManager.EpisodeState.BossDead)
                winTime = Time.unscaledTime;

            if (Time.unscaledTime - winTime < WinPauseSeconds)
            {
                currentAction = new Action();
                resetStartReal = Time.realtimeSinceStartup; // so "Reset took" leaves the pause out
                return;
            }

            // Handle reset sequence if needed
            if (episodeManager.HandleResetSequence(Hero, Boss))
            {
                // Otherwise the last episode's final action stays held, through any fight intro too
                currentAction = new Action();
                return; // Skip normal step processing during reset
            }

            // Step on a **frame independent** fixed time interval. Double precision avoids
            // float32 ULP drift in Time.fixedTime over long sessions (e.g. snapping 0.1s -> 0.125s
            // past 2^18 s); the small epsilon avoids 5 * 0.02f landing a hair below 0.1f.
            if (Time.fixedTimeAsDouble - lastStepTime >= stepInterval - 1e-6)
            {
                // The last step has no action yet. Pause until it does (Update resumes) rather
                // than play on with the old one.
                if (isProcessingStep)
                {
                    if (serverPause == null)
                    {
                        serverPause = TimeManager.CreateTimeControl(0f);
                        serverPauseStartReal = Time.realtimeSinceStartup;
                    }
                    return;
                }
                lastStepTime = Time.fixedTimeAsDouble;
                _ = StepRLAsync();
            }
        }

        private async Task StepRLAsync()
        {
            stepsDue++;
            isProcessingStep = true;
            var stopwatch = System.Diagnostics.Stopwatch.StartNew();

            try
            {
                if (Hero == null)
                {
                    StaticLogger.LogWarning("[RL] Hero is null - waiting for hero to spawn");
                    return;
                }
                if (Boss == null)
                {
                    StaticLogger.LogWarning("[RL] Boss is null - waiting for boss to spawn");
                    return;
                }
                
                // Read the latest pre-UI frame on the main thread right before packing the observation
                currentEncounter.GetScreenCapture()?.UpdateCache();
                float[] currentObservations = currentEncounter.ExtractObservationArray(Hero, Boss);

                // In training, this step also ends the transition the last action led to, and
                // the server stores it
                bool hasReward = !isInEval && hasPreviousStep && previousObservations != null;
                float reward = hasReward
                    ? currentEncounter.CalculateReward(previousObservations, currentObservations, whoDied)
                    : 0f;
                bool done = hasReward && pendingDoneTransition;
                // The first step this episode tells the server to start a new frame stack
                bool episodeStart = !hasActed;
                int bossHp = episodeEndBossHp;
                float episodeSeconds = episodeEndSeconds;

                // Run socket call off the main thread
                var (ok, action) = await Task.Run(() => client.StepAsync(
                    currentObservations, episodeStart, hasReward, reward, done, bossHp, episodeSeconds)).ConfigureAwait(false);
                if (ok && hasReward)
                    transitionsSent++;

                // If this was a terminal transition, clear previous step data: there is no new action, we're in reset
                if (done)
                {
                    StaticLogger.LogInfo($"[RL] Stored final transition with done=true");
                    previousObservations = null;
                    hasPreviousStep = false;
                    pendingDoneTransition = false;
                    whoDied = -1;
                    return;
                }

                if (action != null)
                {
                    currentAction = action;
                    hasActed = true;

                    // Only track previous state during training (needed for the next step's reward)
                    if (!isInEval)
                    {
                        previousObservations = currentObservations;
                        hasPreviousStep = true;
                    }
                }
            }
            catch (Exception e)
            {
                StaticLogger.LogError($"[RL] Error in StepRL: {e.Message}");
            }
            finally
            {
                stepMsTotal += stopwatch.Elapsed.TotalMilliseconds;
                stepsTimed++;
                isProcessingStep = false;
            }
        }

        /// <summary>
        /// Keeps the boss's remaining HP and the fight's length for the final transition, and logs
        /// how many steps the episode got, then starts counting the next one. Paused is real time
        /// spent waiting on late steps.
        /// </summary>
        private void RecordEpisodeEnd(bool bossDied)
        {
            float fightReal = Time.realtimeSinceStartup - episodeStartReal;
            float fightGame = (float)(Time.fixedTimeAsDouble - episodeStartGame);
            episodeEndBossHp = Boss != null ? Boss.hp : 0;
            episodeEndSeconds = fightGame;
            StaticLogger.LogInfo(
                $"[RL] Episode stats: {(bossDied ? "won" : "lost")}, boss HP {episodeEndBossHp}, " +
                $"{fightGame:F1}s game, {fightReal:F1}s real ({pausedReal:F1}s paused), " +
                $"{stepsDue} steps, {transitionsSent} transitions sent, " +
                $"{(stepsTimed > 0 ? stepMsTotal / stepsTimed : 0):F0} ms per step, " +
                $"{(stepsDue > 0 ? (float)framesRendered / stepsDue : 0):F1} frames per step " +
                $"({framesRendered / Mathf.Max(fightReal - pausedReal, 0.001f):F0} fps)");

            stepsDue = transitionsSent = stepsTimed = framesRendered = 0;
            stepMsTotal = 0;
            pausedReal = 0;
            resetStartReal = Time.realtimeSinceStartup;
        }

        private void StartEpisodeClock()
        {
            episodeStartReal = Time.realtimeSinceStartup;
            episodeStartGame = Time.fixedTimeAsDouble;
        }


        /// <summary>
        /// Arm a run: agent control switches on once the game is ready (see UpdateArming).
        /// </summary>
        private void Arm(string why)
        {
            if (episodeManager == null)
            {
                StaticLogger.LogWarning("[RL] Cannot start yet: still loading. Try again from the title screen.");
                return;
            }
            // Turning the agent loose without a way to reset would run one episode and then wedge.
            if (!saveStateResetsActive)
            {
                StaticLogger.LogError("[RL] Cannot start: no savestate to reset to, so episodes could never reset.");
                return;
            }

            // A fresh run: nothing from a previous one should leak into the first transition.
            episodeManager.PrepareForRun();
            previousObservations = null;
            hasPreviousStep = false;
            pendingDoneTransition = false;
            whoDied = -1;
            hasActed = false;

            isArmed = true;
            readySince = -1f;
            lastWaitingLogTime = Time.unscaledTime;
            StaticLogger.LogInfo($"[RL] Armed ({why}). Agent control starts once the game is ready.");
        }

        private void Disarm(string why)
        {
            bool wasRunning = isAgentControlEnabled || isArmed;
            isArmed = false;
            isAgentControlEnabled = false;
            currentAction = new Action();
            isProcessingStep = false;
            // Disarmed mid-reset: do not leave the game playing at the entrance's speed
            episodeManager?.EndFastForward();
            if (wasRunning)
                StaticLogger.LogInfo($"[RL] Agent control disabled ({why}).");
        }

        private void UpdateArming()
        {
            string notReady = GameReadiness.NotReadyReason();
            if (notReady != null)
            {
                readySince = -1f;
                if (Time.unscaledTime - lastWaitingLogTime >= WaitingLogIntervalSeconds)
                {
                    lastWaitingLogTime = Time.unscaledTime;
                    StaticLogger.LogInfo($"[RL] Waiting to start: {notReady}.");
                }
                return;
            }

            if (readySince < 0f)
                readySince = Time.unscaledTime;
            if (Time.unscaledTime - readySince < ReadySeconds)
                return;

            isArmed = false;
            isAgentControlEnabled = true;
            StartEpisodeClock();
            if (showAgentView && GetComponent<ScreenCaptureTest>() == null)
            {
                gameObject.AddComponent<ScreenCaptureTest>().Initialize(currentEncounter?.GetScreenCapture());
                ScreenCaptureTest.ShowPreview = true;
            }
            StaticLogger.LogInfo(Boss == null
                ? "[RL] Agent control enabled. Not in the arena yet, so the first reset loads the encounter."
                : "[RL] Agent control enabled.");

            if (DebugModSaveStates.TrySetGameSpeed(configGameSpeed.Value))
                StaticLogger.LogInfo($"[RL] Game speed {configGameSpeed.Value:0.##}x");
            else
                StaticLogger.LogWarning("[RL] Could not set GameSpeed: DebugMod's Timescale was not found.");
        }

        /// <summary>
        /// A reset we cannot perform means every following episode would fail the same way, so stop
        /// rather than retrying forever. Press P again once the situation is fixed.
        /// </summary>
        private void StopOnResetFailure()
        {
            isArmed = false;
            isAgentControlEnabled = false;
            currentAction = new Action();
            isProcessingStep = false;
            StaticLogger.LogError("[RL] Agent control disabled because the episode could not be reset.");
        }

        private void ResetRL()
        {
            // Clear current action and processing flag
            // Note: We DON'T clear previousObservations/hasPreviousStep here
            // because we need to store the final transition with done=true on the first step of the new episode
            currentAction = new Action();
            isProcessingStep = false;
            hasActed = false;

            if (resetStartReal >= 0f)
                StaticLogger.LogInfo($"[RL] Reset took {Time.realtimeSinceStartup - resetStartReal:F1}s real");
            resetStartReal = -1f;
            StartEpisodeClock();
        }

        /// <summary>
        /// Harmony patch to automatically catch Hero spawns.
        /// </summary>
        [HarmonyPatch(typeof(HeroController), "Awake")]
        public static class HeroController_Awake_Patch
        {
            static void Postfix(HeroController __instance)
            {
                Hero = __instance;
                StaticLogger.LogInfo("[RL] Hero found and assigned (Harmony patch)");
            }
        }

        /// <summary>
        /// Harmony patch to automatically catch Boss spawns.
        /// </summary>
        [HarmonyPatch(typeof(HealthManager), "Awake")]
        public static class HealthManager_Awake_Patch
        {
            static void Postfix(HealthManager __instance)
            {
                // Only assign if we have an encounter configured and this matches
                if (currentEncounter != null && currentEncounter.IsEncounterMatch(__instance))
                {
                    Boss = __instance;
                    StaticLogger.LogInfo($"[RL] Boss locked: {__instance.name} (Harmony patch)");
                }
            }
        }
    }
}
