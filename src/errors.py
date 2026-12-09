class ModelProviderError(RuntimeError):
    """Raised when the LLM provider fails or times out after retry."""