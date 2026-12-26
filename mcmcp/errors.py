"""Errors shared by several modules."""


class BuildError(Exception):
    """A design that can't be rendered or turned into blocks."""


class PlacementError(Exception):
    """Placing stopped because the server can't take the blocks."""


class LlmError(Exception):
    """An AI call that failed, or an answer that can't be used."""


class LlmStopped(LlmError):
    """The AI call was stopped with !designstop."""


class BadReply(LlmError):
    """An answer without what was asked for; raw is the whole answer."""

    def __init__(self, message: str, raw: str) -> None:
        super().__init__(message)
        self.raw = raw
