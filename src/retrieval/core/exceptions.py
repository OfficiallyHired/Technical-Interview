class RetrievalError(RuntimeError):
    """Base class for retrieval failures safe to expose through the CLI."""


class RetrievalUnavailableError(RetrievalError):
    pass


class IndexVerificationError(RetrievalError):
    pass


class CorpusValidationError(RetrievalError, ValueError):
    pass


class EmbeddingError(RetrievalError):
    pass


class EvaluationError(RetrievalError, ValueError):
    pass


__all__ = [
    "CorpusValidationError",
    "EmbeddingError",
    "EvaluationError",
    "IndexVerificationError",
    "RetrievalError",
    "RetrievalUnavailableError",
]
