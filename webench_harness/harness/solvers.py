"""Solvers drive an episode. A solver is any callable(prompt, history) -> reply.

ScriptedSolver replays fixed replies; each item may be a string or a function
of the last observation. It is for qualification and tests only.

A model solver is not included: connecting a model needs an API client and
credentials, and running models is a separate, costed step.
"""


class ScriptedSolver:
    def __init__(self, replies):
        self.replies = list(replies)
        self.i = 0

    def __call__(self, prompt, history):
        if self.i >= len(self.replies):
            return "I have nothing more to do."
        item = self.replies[self.i]
        self.i += 1
        last = history[-1][1] if history else ""
        return item(last) if callable(item) else item


def run_episode(episode, solver, max_steps=None):
    history = []
    steps = 0
    while not episode.done and (max_steps is None or steps < max_steps):
        reply = solver(episode.prompt, history)
        obs = episode.step(reply)
        history.append((reply, obs))
        steps += 1
    return history
