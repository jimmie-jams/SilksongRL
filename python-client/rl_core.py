import ctypes
import sys
from typing import Optional, Dict, Any, List, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.utils import ConstantSchedule, FloatSchedule

from policies import ActorFeaturesExtractor, AsymmetricActorCriticPolicy
from sb3_ppo_override import CustomPPO, latest_checkpoint

model: Optional[CustomPPO] = None
obs_dim: Optional[int] = None
action_shape: Optional[List[int]] = None
current_boss: Optional[str] = None
obs_type: Optional[str] = None          # 'vector', 'hybrid' or 'visual'
vector_obs_dim: Optional[int] = None    # Size of vector portion
visual_width: Optional[int] = None      # Width of visual observation (0 if vector-only)
visual_height: Optional[int] = None     # Height of visual observation (0 if vector-only)
visual_frames: Optional[int] = None     # Latest frames the policy sees (0 if vector-only)
critic_state_dim: int = 0               # Full-state vector for asymmetric critic (0 if unused)
critic_state_source: Optional[str] = None  # 'trailing' (after frame) or 'leading' (before frame)
learning_rate_override: Optional[float] = None  # Set by launcher (--lr) to override fresh or resumed LR
deterministic_eval: bool = False  # Set by launcher (--eval) for deterministic greedy actions
checkpoint_loaded = False

# Every step stores a 160 KB frame stack. After the first big block is freed, glibc serves blocks
# that size from its heap and never hands them back, so the server keeps the most it ever queued.
# Pinning the threshold keeps them mapped separately, returned as soon as they are freed.
if sys.platform.startswith("linux"):
    ctypes.CDLL("libc.so.6").mallopt(-3, 128 * 1024)  # M_MMAP_THRESHOLD

# Per game, the frames its last action was chosen from, the latest last
frame_stacks: Dict[int, np.ndarray] = {}
# Per game, its last action and what it was chosen from: (obs, action, value, log_prob)
last_actions: Dict[int, Tuple[Any, np.ndarray, float, float]] = {}


class DummyEnv(gym.Env):
    """
    Minimal env to satisfy SB3.
    Supports vector-only, hybrid (vector + visual) and visual-only observations. The visual part
    is the latest few frames, stacked as channels.
    """

    def __init__(
        self, 
        obs_size: int, 
        action_space_shape: List[int] = None,
        observation_type: str = "vector",
        vector_obs_size: int = None,
        visual_w: int = 0,
        visual_h: int = 0,
        visual_f: int = 0,
        critic_state_size: int = 0,
    ) -> None:
        super().__init__()
        self.obs_size = obs_size
        self.observation_type = observation_type
        self.vector_obs_size = vector_obs_size if vector_obs_size else obs_size
        self.visual_width = visual_w
        self.visual_height = visual_h
        self.critic_state_size = critic_state_size

        if observation_type != "vector" and visual_w > 0 and visual_h > 0:
            # Dict observation space: the visual part, optionally the policy vector, and
            # optionally the full state for an asymmetric critic
            obs_spaces: Dict[str, spaces.Space] = {
                "visual": spaces.Box(0.0, 1.0, shape=(visual_f, visual_h, visual_w), dtype=np.float32)  # (C, H, W)
            }
            if observation_type == "hybrid":
                obs_spaces["vector"] = spaces.Box(0.0, 1.0, shape=(self.vector_obs_size,), dtype=np.float32)
            if critic_state_size > 0:
                obs_spaces["state"] = spaces.Box(0.0, 1.0, shape=(critic_state_size,), dtype=np.float32)
            self.observation_space = spaces.Dict(obs_spaces)
        else:
            # Flat observation space for vector-only
            self.observation_space = spaces.Box(0.0, 1.0, shape=(obs_size,), dtype=np.float32)
        
        self.action_space = spaces.MultiDiscrete(action_space_shape)

    def _make_obs(self) -> Any:
        """Create a zero observation matching the observation space."""
        if isinstance(self.observation_space, spaces.Dict):
            return {key: np.zeros(space.shape, dtype=np.float32) for key, space in self.observation_space.items()}
        return np.zeros(self.obs_size, dtype=np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        return self._make_obs(), {}

    def step(self, action: np.ndarray) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        return self._make_obs(), 0.0, True, False, {}


def initialize_model(
    obs_size: int, 
    boss_name: str, 
    action_space_shape: List[int] = None,
    observation_type: str = "vector",
    vector_obs_size: int = None,
    visual_w: int = 0,
    visual_h: int = 0,
    visual_f: int = 0
) -> Dict[str, Any]:
    """
    Initialize or load model; returns metadata about the initialization. Only the first game to
    connect builds the model. The others join it, and must be playing the same thing.
    """
    global model, obs_dim, action_shape, current_boss, obs_type, vector_obs_dim
    global visual_width, visual_height, visual_frames, critic_state_dim, critic_state_source, checkpoint_loaded

    if model is not None:
        joining = (boss_name, obs_size, list(action_space_shape or []), observation_type,
                   vector_obs_size, visual_w, visual_h, visual_f)
        running = (current_boss, obs_dim, list(action_shape or []), obs_type,
                   vector_obs_dim, visual_width, visual_height, visual_frames)
        if joining != running:
            raise ValueError(
                f"The server is already training {current_boss} (observation size {obs_dim}, "
                f"actions {action_shape}). A game on {boss_name} (observation size {obs_size}, "
                f"actions {action_space_shape}) cannot join it.")
        return {
            "initialized": True,
            "boss_name": boss_name,
            "observation_size": obs_dim,
            "checkpoint_loaded": checkpoint_loaded,
        }

    obs_dim = obs_size
    current_boss = boss_name
    obs_type = observation_type
    vector_obs_dim = vector_obs_size
    visual_width = visual_w
    visual_height = visual_h
    visual_frames = visual_f
    action_shape = action_space_shape

    # Detect privileged full-state vector sent alongside the frame for an asymmetric critic:
    # - hybrid encounters like Karmelita append it after the frame ([vector | visual | state])
    # - visual-only encounters may send it before the frame ([state | visual])
    available_state_dim = 0
    available_state_source: Optional[str] = None
    if observation_type != "vector" and visual_w > 0 and visual_h > 0:
        frame_end = (vector_obs_size or 0) + visual_w * visual_h
        trailing = obs_size - frame_end
        if trailing > 0:
            available_state_dim = trailing
            available_state_source = "trailing"
        elif observation_type == "visual" and (vector_obs_size or 0) > 0:
            available_state_dim = vector_obs_size
            available_state_source = "leading"

    checkpoint_path = latest_checkpoint(boss_name)
    is_visual = observation_type != "vector" and visual_w > 0 and visual_h > 0
    # The CNN trains several times faster on a GPU; SB3 recommends CPU for MLP-only policies
    device = "auto" if is_visual else "cpu"

    print(f"[RLCore] Observation type: {obs_type}")
    print(f"[RLCore] Total obs size: {obs_dim}, Vector obs size: {vector_obs_dim}")
    if is_visual:
        print(f"[RLCore] Visual obs: {visual_frames} frame(s) of {visual_width}x{visual_height}"
              + (", vector only used for critic/reward" if obs_type == "visual" else ""))
    print(f"[RLCore] Action space shape: {action_space_shape}")

    if checkpoint_path:
        print(f"[RLCore] Loading checkpoint: {checkpoint_path}")
        load_kwargs: Dict[str, Any] = dict(device=device, boss_name=boss_name)
        if learning_rate_override is not None:
            load_kwargs["custom_objects"] = {
                "learning_rate": learning_rate_override,
                "lr_schedule": FloatSchedule(ConstantSchedule(learning_rate_override)),
            }
        model = CustomPPO.load(checkpoint_path, **load_kwargs)
        if learning_rate_override is not None:
            for group in model.policy.optimizer.param_groups:
                group["lr"] = learning_rate_override
            print(f"[RLCore] Overrode learning_rate -> {learning_rate_override:g}")
        has_state = isinstance(model.observation_space, spaces.Dict) and "state" in model.observation_space.spaces
        critic_state_dim = available_state_dim if has_state else 0
        critic_state_source = available_state_source if has_state else None

        expected_env = DummyEnv(
            obs_size,
            action_space_shape,
            observation_type=observation_type,
            vector_obs_size=vector_obs_size,
            visual_w=visual_w,
            visual_h=visual_h,
            visual_f=visual_f,
            critic_state_size=critic_state_dim,
        )
        if model.observation_space != expected_env.observation_space:
            raise ValueError(
                f"Checkpoint observation space {model.observation_space} does not match "
                f"encounter {expected_env.observation_space}")
        if model.action_space != expected_env.action_space:
            raise ValueError(
                f"Checkpoint action space {model.action_space} does not match "
                f"encounter {expected_env.action_space}")

        checkpoint_loaded = True
        print(f"[RLCore] Active hyperparams: lr={model.lr_schedule(1.0):g}, n_steps={model.n_steps}, "
              f"batch_size={model.batch_size}, n_epochs={model.n_epochs}, "
              f"clip_range={model.clip_range(1.0):g}, ent_coef={model.ent_coef:g}, target_kl={model.target_kl}")
        if deterministic_eval:
            print("[RLCore] Evaluation mode: deterministic (argmax) actions enabled")
        # A checkpoint keeps the architecture it was saved with
        if is_visual and not model.policy_kwargs.get("features_extractor_kwargs", {}).get("normalized_image"):
            print("[RLCore] WARNING: this checkpoint is from before the CNN and flattens the screen into the MLP. "
                  "Delete it to start a new model that sees the screen through a CNN.")
        elif available_state_dim > 0 and not has_state:
            print("[RLCore] WARNING: this checkpoint predates the asymmetric critic / CoordImpalaCNN. "
                  "Move or delete it to start fresh with the new architecture.")
    else:
        critic_state_dim = available_state_dim
        critic_state_source = available_state_source
        env = DummyEnv(
            obs_size,
            action_space_shape,
            observation_type=observation_type,
            vector_obs_size=vector_obs_size,
            visual_w=visual_w,
            visual_h=visual_h,
            visual_f=visual_f,
            critic_state_size=critic_state_dim,
        )

        if is_visual:
            if critic_state_dim > 0:
                policy: Any = AsymmetricActorCriticPolicy
                policy_kwargs = dict(
                    net_arch=[256, 256, 128],
                    normalize_images=False,
                    features_extractor_class=ActorFeaturesExtractor,
                    features_extractor_kwargs=dict(normalized_image=True),
                )
                policy_desc = f"AsymmetricActorCriticPolicy (actor: CoordImpalaCNN, critic: {critic_state_dim}-dim state)"
            else:
                policy = "MultiInputPolicy"
                policy_kwargs = dict(
                    net_arch=[256, 256, 128],
                    normalize_images=False,
                    share_features_extractor=False,
                    features_extractor_class=ActorFeaturesExtractor,
                    features_extractor_kwargs=dict(normalized_image=True),
                )
                policy_desc = "MultiInputPolicy (separate CoordImpalaCNN for actor & critic)"
        else:
            policy = "MlpPolicy"
            policy_kwargs = dict(net_arch=[256, 256, 128])
            policy_desc = "MlpPolicy"

        lr = learning_rate_override if learning_rate_override is not None else 1e-4
        print(f"[RLCore] No checkpoint found, initializing fresh model")
        print(f"[RLCore] Using policy: {policy_desc}")
        model = CustomPPO(
            policy,
            env,
            boss_name=boss_name,
            verbose=1,
            n_steps=1024,
            batch_size=512,
            learning_rate=lr,
            ent_coef=0.005,
            clip_range=0.2,
            n_epochs=4,
            target_kl=0.02,
            gamma=0.99,
            gae_lambda=0.95,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            device=device,
        )
        checkpoint_loaded = False

        initial_path = model.save_checkpoint()
        print(f"[RLCore] Saved initial checkpoint: {initial_path}")

    return {
        "initialized": True,
        "boss_name": boss_name,
        "observation_size": obs_dim,
        "checkpoint_loaded": checkpoint_loaded,
    }


def _convert_to_obs(state: np.ndarray) -> Any:
    """Convert flat state array to observation format (flat, or dict with the one frame sent).
    Trailing state after the frame is routed to 'state' for the asymmetric critic when enabled."""
    state_arr = np.array(state, dtype=np.float32)
    if obs_type == "vector" or visual_width == 0:
        return state_arr
    frame_end = vector_obs_dim + visual_height * visual_width
    obs = {"visual": state_arr[vector_obs_dim:frame_end].reshape(1, visual_height, visual_width)}  # (C, H, W)
    if obs_type == "hybrid":
        # A copy: a slice would keep the whole state alive with every stored step
        obs["vector"] = state_arr[:vector_obs_dim].copy()
    if critic_state_dim > 0:
        if critic_state_source == "trailing":
            obs["state"] = state_arr[frame_end:].copy()
        elif critic_state_source == "leading":
            obs["state"] = state_arr[:vector_obs_dim].copy()
    return obs


def step(game_id: int, state: np.ndarray, episode_start: bool, reward: Optional[float], done: bool,
         boss_hp: int, episode_seconds: float) -> Optional[List[int]]:
    """
    One step of a game. If it sent a reward (training), store the transition its last action led
    to, then choose its next action from the same pass that gives the value and log-probability
    to store that one with. Returns None when done: the episode is over, there is nothing to act on.
    """
    if model is None:
        raise ValueError("Model not initialized")
    if len(state) != obs_dim:
        raise ValueError(f"Expected obs size {obs_dim}, got {len(state)}")

    obs = _convert_to_obs(state)
    if isinstance(obs, dict):
        # An episode starts with copies of its first frame
        stack = frame_stacks.get(game_id)
        if episode_start or stack is None:
            stack = np.repeat(obs["visual"], visual_frames, axis=0)
        else:
            stack = np.concatenate([stack[1:], obs["visual"]])
        frame_stacks[game_id] = obs["visual"] = stack

    # None if the server restarted since the last action
    previous = last_actions.pop(game_id, None)
    if reward is not None and previous is not None:
        model.store_transition(game_id, *previous, reward, obs, done, boss_hp, episode_seconds)
    if done:
        return None

    action, value, log_prob = model.act(obs, deterministic=deterministic_eval)
    last_actions[game_id] = (obs, action, value, log_prob)
    return action.tolist()


def remove_game(game_id: int) -> None:
    """A game disconnected: forget its unfinished steps."""
    frame_stacks.pop(game_id, None)
    last_actions.pop(game_id, None)
    if model is not None:
        model.remove_game(game_id)


