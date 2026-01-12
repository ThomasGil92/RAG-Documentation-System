"""Configuration module for application settings.

This module handles environment variables and application configuration
using Pydantic Settings for type-safe configuration management.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    Attributes:
        secret_key: Secret key used for JWT token encoding/decoding
        algorithm: Algorithm used for JWT token signing (e.g., 'HS256')
    """

    OPENAI_API_KEY: str

    # Configuration to load settings from .env file
    model_config = SettingsConfigDict(env_file=".env")


# Global settings instance used throughout the application
settings = Settings()
