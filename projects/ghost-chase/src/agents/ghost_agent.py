"""Ghost-specific DQN policy."""
from .dqn import DQNAgent


class GhostAgent(DQNAgent):
    def __init__(self, **kwargs) -> None:
        super().__init__(role='ghost', **kwargs)
