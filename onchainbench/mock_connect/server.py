"""The old import path of `Timeoutish`, kept only so already-frozen held-out task code keeps importing.

Nothing in the bench imports it. It goes at the next re-freeze of the held-out tasks."""

from onchainbench.fork_server import Timeoutish

__all__ = ["Timeoutish"]
