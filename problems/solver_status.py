"""Recoverable termination of an online LP; not a programming or licensing error."""

class OnlineSolveFailure(RuntimeError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)
