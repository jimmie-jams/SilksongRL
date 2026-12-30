import csv
import json
import os
import re
from dataclasses import dataclass, field
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import DictRolloutBuffer
from stable_baselines3.common.distributions import (
    BernoulliDistribution,
    CategoricalDistribution,
    MultiCategoricalDistribution,
)
from stable_baselines3.common.type_aliases import DictRolloutBufferSamples
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Optional, Tuple


# Checkpoints at multiples of this many attempts are kept, the rest get replaced by the next save
KEEP_EVERY = 1000

# What SB3's train() records about each update, appended to models/<boss>/updates.csv
UPDATE_METRICS = ("entropy_loss", "policy_gradient_loss", "value_loss", "approx_kl", "clip_fraction",
                  "explained_variance")


def _boss_directory(boss_name: str) -> str:
    return os.path.join("models", boss_name)


def _checkpoints(boss_name: str) -> Dict[int, str]:
    """Checkpoints in the boss's folder, keyed by the attempt count in their name (Lace_1_350.zip)."""
    boss_dir = _boss_directory(boss_name)
    if not os.path.isdir(boss_dir):
        return {}

    pattern = re.compile(rf"{re.escape(boss_name)}_(\d+)\.zip")
    found = {}
    for file_name in os.listdir(boss_dir):
        match = pattern.fullmatch(file_name)
        if match:
            found[int(match.group(1))] = os.path.join(boss_dir, file_name)
    return found


def latest_checkpoint(boss_name: str) -> Optional[str]:
    checkpoints = _checkpoints(boss_name)
    return checkpoints[max(checkpoints)] if checkpoints else None


def _stats_path(checkpoint_path: str) -> str:
    return os.path.splitext(checkpoint_path)[0] + ".json"


@dataclass
class _Step:
    obs: Any
    action: np.ndarray
    reward: float
    episode_start: bool
    value: float
    log_prob: float


@dataclass
class _Game:
    """One connected game's steps since its last update, and where its current episode stands."""
    steps: List[_Step] = field(default_factory=list)
    last_done: bool = False
    next_obs: Any = None
    episode_reward: float = 0.0
    episode_steps: int = 0


class _DeviceDictRolloutBuffer(DictRolloutBuffer):
    """
    Moves the whole rollout to the policy's device once and slices minibatches there. SB3 gathers
    every minibatch in RAM and copies it over, which was nearly all of an update's time.
    """

    FIELDS = ("actions", "values", "log_probs", "advantages", "returns")

    def get(self, batch_size: Optional[int] = None):
        if not self.generator_ready:
            # Flattened as SB3 does. The observations move over for good. The rest stay arrays as
            # well, since train() reads values and returns once it is done.
            self.observations = {key: torch.as_tensor(self.swap_and_flatten(obs), device=self.device)
                                 for key, obs in self.observations.items()}
            for name in self.FIELDS:
                setattr(self, name, self.swap_and_flatten(getattr(self, name)))
            # Actions cast to float32, as SB3 does per minibatch
            self.on_device = {name: torch.as_tensor(getattr(self, name).astype(np.float32, copy=False), device=self.device)
                              for name in self.FIELDS}
            self.generator_ready = True
        yield from super().get(batch_size)

    def _get_samples(self, batch_inds: np.ndarray, env: Any = None) -> DictRolloutBufferSamples:
        batch_inds = torch.as_tensor(batch_inds, device=self.device)
        fields = self.on_device
        return DictRolloutBufferSamples(
            observations={key: obs[batch_inds] for key, obs in self.observations.items()},
            actions=fields["actions"][batch_inds],
            old_values=fields["values"][batch_inds].flatten(),
            old_log_prob=fields["log_probs"][batch_inds].flatten(),
            advantages=fields["advantages"][batch_inds].flatten(),
            returns=fields["returns"][batch_inds].flatten(),
        )


class _CudaActGraph:
    """
    Captures the policy's batch-1 forward pass (features -> action_logits, value) into a single
    CUDA Graph so act() submits one GPU graph replay instead of dozens of small kernels.
    Action sampling runs on CPU from the tiny logits vector. Because Adam updates policy weights
    in-place, the captured graph stays valid across PPO updates without recapture.
    """

    def __init__(self, policy: Any, sample_obs: Any) -> None:
        self.policy = policy
        self.is_dict = isinstance(sample_obs, dict)
        device = policy.device

        if self.is_dict:
            self.cpu_obs = {
                k: torch.empty((1,) + np.asarray(v).shape, dtype=torch.float32, pin_memory=True)
                for k, v in sample_obs.items()
            }
            self.static_obs: Any = {
                k: torch.empty_like(t, device=device) for k, t in self.cpu_obs.items()
            }
        else:
            arr = np.asarray(sample_obs, dtype=np.float32)
            self.cpu_obs = torch.empty((1,) + arr.shape, dtype=torch.float32, pin_memory=True)
            self.static_obs = torch.empty_like(self.cpu_obs, device=device)

        policy.set_training_mode(False)
        self._copy_in(sample_obs)

        # Warm up on a side stream so cuDNN/cuBLAS initialize workspaces outside capture
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(3):
                self._forward()
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.no_grad():
            self.static_logits, self.static_value = self._forward()

    def _copy_in(self, obs: Any) -> None:
        if self.is_dict:
            for k, v in obs.items():
                self.cpu_obs[k].copy_(torch.as_tensor(v, dtype=torch.float32).unsqueeze(0))
                self.static_obs[k].copy_(self.cpu_obs[k], non_blocking=True)
        else:
            self.cpu_obs.copy_(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            self.static_obs.copy_(self.cpu_obs, non_blocking=True)

    def _forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.policy.extract_features(self.static_obs)
        if self.policy.share_features_extractor:
            latent_pi, latent_vf = self.policy.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.policy.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.policy.mlp_extractor.forward_critic(vf_features)
        return self.policy.action_net(latent_pi), self.policy.value_net(latent_vf)

    def act(self, obs: Any, deterministic: bool = False) -> Tuple[np.ndarray, float, float]:
        with torch.no_grad():
            self._copy_in(obs)
            self.graph.replay()
            logits = self.static_logits.cpu()
            value = self.static_value.item()
            dist = self.policy.action_dist.proba_distribution(action_logits=logits)
            action = dist.mode() if deterministic else dist.sample()
            log_prob = dist.log_prob(action)
        return action.numpy()[0], value, log_prob.item()


def _stack(observations: List[Any]) -> Any:
    """Batch per-game observations, flat arrays or dicts of arrays."""
    if isinstance(observations[0], dict):
        return {key: np.stack([o[key] for o in observations]) for key in observations[0]}
    return np.stack(observations)



class CustomPPO(PPO):
    # Training stats, saved next to each checkpoint (Lace_1_350.json) rather than inside it
    STATS = ("episodes_completed", "times_trained", "episode_rewards", "episode_boss_hp", "episode_seconds",
             "episode_steps")

    def __init__(
        self,
        *args: Any,
        boss_name: Optional[str] = None,
        save_freq: int = 50,
        **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)

        self.boss_name = boss_name
        self.save_freq = save_freq

        self.times_trained = 0
        self.episodes_completed = 0
        self.episode_rewards: List[float] = []
        # Per episode like episode_rewards: the boss's HP when it ended, its length in game seconds,
        # and how many steps it got
        self.episode_boss_hp: List[int] = []
        self.episode_seconds: List[float] = []
        self.episode_steps: List[int] = []

        # Keyed by the server's connection id. Never saved: unfinished steps die with the server.
        self.games: Dict[int, _Game] = {}
        self._act_graph: Optional[_CudaActGraph] = None

        # Initilalize logger or SB3 complains
        if not hasattr(self, '_logger') or self._logger is None:
            from stable_baselines3.common.logger import configure
            self._logger = configure()

        # Only reset buffer if it exists (it won't exist during .load())
        if hasattr(self, 'rollout_buffer') and self.rollout_buffer is not None:
            self.rollout_buffer.reset()
    

    @property
    def logger(self):
        return self._logger

    def _excluded_save_params(self) -> List[str]:
        return super()._excluded_save_params() + list(self.STATS) + ["games", "_act_graph"]

    @classmethod
    def load(cls, path: str, **kwargs: Any) -> "CustomPPO":
        # kwargs (boss_name too) end up as attributes, overriding what the checkpoint stored
        model = super().load(path, **kwargs)

        # Older checkpoints have no .json, their stats are inside the zip and already restored
        stats_path = _stats_path(path)
        if os.path.exists(stats_path):
            with open(stats_path) as f:
                model.__dict__.update(json.load(f))
        elif model.episodes_completed == 0:
            print(f"[CustomPPO] No {os.path.basename(stats_path)} next to the checkpoint, stats start from 0")

        return model


    def save_checkpoint(self) -> str:
        """
        Save as models/<boss>/<boss>_<attempts>.zip plus its stats .json,
        replacing the previous checkpoint unless it's a keeper.
        """
        previous = _checkpoints(self.boss_name)

        boss_dir = _boss_directory(self.boss_name)
        os.makedirs(boss_dir, exist_ok=True)
        path = os.path.join(boss_dir, f"{self.boss_name}_{self.episodes_completed}.zip")
        self.save(path)
        with open(_stats_path(path), "w") as f:
            json.dump({name: getattr(self, name) for name in self.STATS}, f)
        # self.plot_rewards(boss_dir)

        for attempts, old_path in previous.items():
            keeper = attempts > 0 and attempts % KEEP_EVERY == 0
            if old_path != path and not keeper:
                os.remove(old_path)
                if os.path.exists(_stats_path(old_path)):
                    os.remove(_stats_path(old_path))
        return path


    def plot_rewards(self, save_dir: str) -> None:
        """Generate and save a plot of episode rewards."""

        if len(self.episode_rewards) == 0:
            raise ValueError(f"No rewards to plot for {self.boss_name}")
        
        plt.figure(figsize=(12, 6))

        rewards = np.asarray(self.episode_rewards, dtype=np.float32)
        episodes = list(range(1, len(self.episode_rewards) + 1))
        
        plt.plot(episodes, rewards, alpha=0.3, label='Episode Rewards', color='blue')
        
        window = self.save_freq // 2
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ma_start = window
        ma_episodes = list(range(ma_start, ma_start + len(moving_avg)))
        plt.plot(ma_episodes, moving_avg, label=f'{window}-Episode Moving Average Rewards', 
                color='red', linewidth=2)
        
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.title(f'Training Progress - {self.boss_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plot_path = os.path.join(save_dir, 'training_rewards.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()


    def _obs_to_tensor(self, obs: Any) -> torch.Tensor:
        """Convert observation (flat array or dict) to tensor for policy."""
        if isinstance(obs, dict):
            # Dict observation - convert each part
            return {k: torch.as_tensor(v).float().unsqueeze(0).to(self.device) for k, v in obs.items()}
        else:
            # Flat array observation
            if not isinstance(obs, np.ndarray):
                obs = np.array(obs, dtype=np.float32)
            return torch.as_tensor(obs).float().unsqueeze(0).to(self.device)

    def act(self, obs: Any, deterministic: bool = False) -> Tuple[np.ndarray, float, float]:
        """An action for one observation, with the value and log-probability to store it with."""
        if (
            self.device.type == "cuda"
            and isinstance(
                self.policy.action_dist,
                (CategoricalDistribution, MultiCategoricalDistribution, BernoulliDistribution),
            )
        ):
            graph = getattr(self, "_act_graph", None)
            if graph is None:
                graph = self._act_graph = _CudaActGraph(self.policy, obs)
            return graph.act(obs, deterministic=deterministic)

        self.policy.set_training_mode(False)
        with torch.no_grad():
            action, value, log_prob = self.policy(self._obs_to_tensor(obs), deterministic=deterministic)
        return action.cpu().numpy()[0], value.item(), log_prob.item()

    def store_transition(
        self,
        game_id: int,
        obs: Any,  # np.ndarray or Dict[str, np.ndarray]
        action: np.ndarray,
        value: float,
        log_prob: float,
        reward: float,
        next_obs: Any,
        done: bool,
        boss_hp: int,
        episode_seconds: float
    ) -> None:
        """
        Store one of a game's transitions, and train once there are enough (_train_while_ready).
        action, value and log_prob are what act() gave for obs. boss_hp and episode_seconds
        describe how the episode went, and are only read when done.
        """
        game = self.games.setdefault(game_id, _Game())
        game.episode_reward += reward
        game.episode_steps += 1
        if done:
            self.episodes_completed += 1
            self.episode_rewards.append(game.episode_reward)
            self.episode_boss_hp.append(boss_hp)
            self.episode_seconds.append(round(episode_seconds, 1))
            self.episode_steps.append(game.episode_steps)
            game.episode_reward = 0.0
            game.episode_steps = 0

            if self.save_freq and self.episodes_completed % self.save_freq == 0:
                path = self.save_checkpoint()
                print(f"Checkpoint saved after {self.episodes_completed} episodes: {path}")

        game.steps.append(_Step(obs, action, reward, game.last_done, value, log_prob))
        game.last_done = done
        game.next_obs = next_obs

        self._train_while_ready()


    def remove_game(self, game_id: int) -> None:
        """A game disconnected. Drop its unfinished steps so it does not hold up the others."""
        self.games.pop(game_id, None)
        self._train_while_ready()


    def _train_while_ready(self) -> None:
        # Train once every game has a full share. Games that get there first keep playing, and
        # their extra steps go into the next update. Once a game has two shares queued, train
        # without the games still short: one that stopped sending steps (P, a failed reset) or
        # runs slower would otherwise hold up training while the others' steps pile up.
        n = self.n_steps
        while True:
            full = [g for g in self.games.values() if len(g.steps) >= n]
            if not full or (len(full) < len(self.games) and max(len(g.steps) for g in full) < 2 * n):
                return
            self._train_on_games(full)


    def _train_on_games(self, games: List[_Game]) -> None:
        """Train on n_steps from each of these games, one buffer column per game."""
        n = self.n_steps

        # Bootstrap from what follows each game's share: its next stored step if it has one,
        # otherwise the observation its latest transition ended on
        last_values, dones = [], []
        for game in games:
            if len(game.steps) > n:
                last_values.append(game.steps[n].value)
                dones.append(game.steps[n].episode_start)
            else:
                with torch.no_grad():
                    last_values.append(self.policy.predict_values(self._obs_to_tensor(game.next_obs)).item())
                dones.append(game.last_done)

        buffer_class = _DeviceDictRolloutBuffer if self.rollout_buffer_class is DictRolloutBuffer else self.rollout_buffer_class
        buffer = buffer_class(
            n,
            self.observation_space,
            self.action_space,
            device=self.device,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            n_envs=len(games),
            **self.rollout_buffer_kwargs,
        )
        if isinstance(buffer.observations, dict):
            # Lay each game's observations out one after another. SB3 flattens the buffer that way
            # before training, which is then a view rather than a copy of every frame.
            buffer.observations = {key: np.zeros((obs.shape[1], obs.shape[0]) + obs.shape[2:], obs.dtype).swapaxes(0, 1)
                                   for key, obs in buffer.observations.items()}
        for t in range(n):
            row = [game.steps[t] for game in games]
            buffer.add(
                obs=_stack([step.obs for step in row]),
                action=np.array([step.action for step in row]),
                reward=np.array([step.reward for step in row], dtype=np.float32),
                episode_start=np.array([step.episode_start for step in row], dtype=np.float32),
                value=torch.tensor([step.value for step in row]),
                log_prob=torch.tensor([step.log_prob for step in row]),
            )
            # In the buffer now, so let go of the step's copy as we go
            for game in games:
                game.steps[t] = None
        buffer.compute_returns_and_advantage(
            last_values=torch.tensor(last_values), dones=np.array(dones, dtype=np.float32)
        )
        for game in games:
            del game.steps[:n]

        print(f"[CustomPPO] Training on {len(games)} game(s) x {n} steps")
        self.rollout_buffer = buffer
        self.train()
        # Not needed until the next update, which builds its own
        self.rollout_buffer = None
        self.times_trained += 1
        self._log_update()


    def _log_update(self) -> None:
        """Append the update's metrics to updates.csv. SB3 records them, but only learn() would write them out."""
        path = os.path.join(_boss_directory(self.boss_name), "updates.csv")
        new_file = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(("update", "episodes") + UPDATE_METRICS)
            writer.writerow([self.times_trained, self.episodes_completed] +
                            [self.logger.name_to_value[f"train/{name}"] for name in UPDATE_METRICS])
