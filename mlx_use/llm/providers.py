import os
from abc import ABC, abstractmethod
from enum import Enum
from typing import Optional, Dict, Any

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import SecretStr


class LLM(Enum):
    DEEPSEEK = "deepseek"
    CLAUDE = "claude"
    OPENAI = "openai"
    GEMINI = "gemini"


class LLMConfig:
    """Configuration class for LLM providers."""

    PROVIDERS = {
        LLM.DEEPSEEK: {"class": ChatOpenAI, "default_params": {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat"}},
        LLM.CLAUDE: {"class": ChatAnthropic, "default_params": {"model_name": "claude-3-7-sonnet-20250219"}},
        LLM.OPENAI: {"class": ChatOpenAI, "default_params": {"model": "gpt-4o"}},
        LLM.GEMINI: {"class": ChatGoogleGenerativeAI, "default_params": {"model": "gemini-2.0-flash"}},
    }

    def __init__(self, provider_name: LLM, env_var: str, params: Optional[Dict[str, Any]] = None):
        self.provider_class = self.PROVIDERS[provider_name]["class"]
        self.env_var = env_var
        self.params = {**self.PROVIDERS[provider_name].get("default_params", {}), **(params or {})}

    def get_api_key(self) -> str:
        api_key = os.getenv(self.env_var)
        if not api_key:
            raise ValueError(f"{self.env_var} environment variable not set")
        return api_key


class LLMProvider(ABC):
    """Strategy interface for LLM providers"""

    @abstractmethod
    def get_llm(self, config: Optional[LLMConfig] = None) -> BaseChatModel:
        """Return the LLM instance"""
        pass


class GenericLLMProvider(LLMProvider):
    """Generic LLM provider implementation using dynamic configuration."""

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config

    def get_llm(self, params: Optional[Dict[str, Any]] = None) -> BaseChatModel:
        try:
            merged_params = {**self.config.params, **(params or {})}
            return self.config.provider_class(
                api_key=SecretStr(self.config.get_api_key()),
                **merged_params
            )
        except Exception as e:
            print(f"Error initializing {self.config.provider_class} LLM: {e}")
            raise
