from mlx_use.llm.providers import LLMProvider, GenericLLMProvider, LLMConfig


class LLMFactory:
    """Factory for creating LLM providers"""

    @staticmethod
    def create_provider(config: LLMConfig) -> LLMProvider:
        """Create an LLM provider based on the given name"""
        return GenericLLMProvider(config)
