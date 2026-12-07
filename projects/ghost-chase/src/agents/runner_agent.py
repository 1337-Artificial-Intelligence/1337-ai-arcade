"""Runner-specific DQN policy."""
from .dqn import DQNAgent


class RunnerAgent(DQNAgent):
    def __init__(self, **kwargs) -> None:
        super().__init__(role='runner', **kwargs)
