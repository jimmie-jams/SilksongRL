from typing import Any, Dict, List, Optional, Tuple, Type, Union

import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.preprocessing import get_flattened_obs_dim, is_image_space
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.utils import get_device


class _ResBlock(nn.Module):
    """Pre-activation residual block using GroupNorm + SiLU (batch-size independent, no dead ReLUs)."""

    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class CoordImpalaCNN(BaseFeaturesExtractor):
    """
    IMPALA-style residual CNN with CoordConv channels, GroupNorm, and SiLU.

    Compared to SB3's NatureCNN:
    - 3x3 convs + stride-2 max pooling keep small sprites and projectiles sharp (instead of 8x8 stride-4).
    - CoordConv appends normalized (x, y) grids so the policy can read arena positions directly.
    - GroupNorm + SiLU + LayerNorm eliminate dead-ReLU collapse.
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        features_dim: int = 256,
        channels: Tuple[int, ...] = (16, 32, 32, 64),
        normalized_image: bool = True,
    ) -> None:
        super().__init__(observation_space, features_dim)
        in_channels, height, width = observation_space.shape

        ys = torch.linspace(-1.0, 1.0, height).view(1, 1, height, 1).expand(1, 1, height, width)
        xs = torch.linspace(-1.0, 1.0, width).view(1, 1, 1, width).expand(1, 1, height, width)
        self.register_buffer("coords", torch.cat([xs, ys], dim=1), persistent=False)

        layers: List[nn.Module] = []
        c_in = in_channels + 2
        for c_out in channels:
            layers.append(nn.Conv2d(c_in, c_out, kernel_size=3, padding=1))
            layers.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
            layers.append(_ResBlock(c_out))
            c_in = c_out
        layers.append(nn.GroupNorm(8, c_in))
        layers.append(nn.SiLU())
        layers.append(nn.Flatten())
        self.cnn = nn.Sequential(*layers)

        with torch.no_grad():
            n_flatten = self.cnn(torch.zeros(1, in_channels + 2, height, width)).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.LayerNorm(features_dim),
            nn.SiLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        coords = self.coords.expand(observations.shape[0], -1, -1, -1)
        return self.linear(self.cnn(torch.cat([observations, coords], dim=1)))


class ActorFeaturesExtractor(BaseFeaturesExtractor):
    """
    Dict features extractor for the actor: encodes image keys with CoordImpalaCNN, flattens
    policy vector keys, and ignores privileged critic-only keys (like 'state').
    """

    def __init__(
        self,
        observation_space: spaces.Dict,
        cnn_output_dim: int = 256,
        normalized_image: bool = True,
        exclude_keys: Tuple[str, ...] = ("state",),
    ) -> None:
        super().__init__(observation_space, features_dim=1)
        extractors: Dict[str, nn.Module] = {}
        total_concat_size = 0

        for key, subspace in observation_space.spaces.items():
            if key in exclude_keys:
                continue
            if is_image_space(subspace, normalized_image=normalized_image):
                extractors[key] = CoordImpalaCNN(
                    subspace, features_dim=cnn_output_dim, normalized_image=normalized_image
                )
                total_concat_size += cnn_output_dim
            else:
                extractors[key] = nn.Flatten()
                total_concat_size += get_flattened_obs_dim(subspace)

        if not extractors:
            raise ValueError(f"ActorFeaturesExtractor found no actor keys in {list(observation_space.spaces)}")

        self.extractors = nn.ModuleDict(extractors)
        self._features_dim = total_concat_size

    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([extractor(observations[key]) for key, extractor in self.extractors.items()], dim=1)


class CriticStateExtractor(BaseFeaturesExtractor):
    """Dict features extractor for the critic: reads and flattens only the privileged 'state' key."""

    def __init__(self, observation_space: spaces.Dict, state_key: str = "state") -> None:
        state_space = observation_space.spaces[state_key]
        super().__init__(observation_space, features_dim=get_flattened_obs_dim(state_space))
        self.state_key = state_key
        self.flatten = nn.Flatten()

    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.flatten(observations[self.state_key])


class _AsymmetricMlpExtractor(nn.Module):
    """MlpExtractor variant where policy_net and value_net accept different input feature sizes."""

    def __init__(
        self,
        pi_feature_dim: int,
        vf_feature_dim: int,
        net_arch: Union[List[int], Dict[str, List[int]]],
        activation_fn: Type[nn.Module],
        device: Union[torch.device, str] = "auto",
    ) -> None:
        super().__init__()
        device = get_device(device)
        if isinstance(net_arch, dict):
            pi_dims = net_arch.get("pi", [])
            vf_dims = net_arch.get("vf", [])
        else:
            pi_dims = vf_dims = net_arch

        pi_layers: List[nn.Module] = []
        last_pi = pi_feature_dim
        for dim in pi_dims:
            pi_layers.append(nn.Linear(last_pi, dim))
            pi_layers.append(activation_fn())
            last_pi = dim

        vf_layers: List[nn.Module] = []
        last_vf = vf_feature_dim
        for dim in vf_dims:
            vf_layers.append(nn.Linear(last_vf, dim))
            vf_layers.append(activation_fn())
            last_vf = dim

        self.latent_dim_pi = last_pi
        self.latent_dim_vf = last_vf
        self.policy_net = nn.Sequential(*pi_layers).to(device)
        self.value_net = nn.Sequential(*vf_layers).to(device)

    def forward(self, features: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features[0]), self.forward_critic(features[1])

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)


class AsymmetricActorCriticPolicy(MultiInputActorCriticPolicy):
    """
    Asymmetric Actor-Critic for Dict observations containing a privileged 'state' key.

    The actor sees only its own observations ('visual' and optionally 'vector') through
    features_extractor_class (defaulting to ActorFeaturesExtractor). The critic sees only
    'state' through CriticStateExtractor, so value-function gradients never touch the actor's
    CNN and advantage estimates benefit from the exact game state during training.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["share_features_extractor"] = False
        kwargs.setdefault("features_extractor_class", ActorFeaturesExtractor)
        super().__init__(*args, **kwargs)

    def make_features_extractor(self) -> BaseFeaturesExtractor:
        # ActorCriticPolicy.__init__ calls this twice when share_features_extractor=False:
        # first for self.features_extractor (pi, currently None from BaseModel.__init__),
        # then for self.vf_features_extractor (vf).
        if getattr(self, "features_extractor", None) is not None:
            return CriticStateExtractor(self.observation_space)
        return super().make_features_extractor()

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = _AsymmetricMlpExtractor(
            self.pi_features_extractor.features_dim,
            self.vf_features_extractor.features_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
        )
