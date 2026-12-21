"""Creates the chat model the agent talks to.

This is the only module that knows which LLM provider is in use. It returns a
LangChain `BaseChatModel`, so the rest of the code (the graph's `agent` node,
`bind_tools`, `invoke`) works the same whether the model is:

  - LLM_PROVIDER=bedrock    -> ChatBedrockConverse (AWS Bedrock Converse API, AWS credentials)
  - LLM_PROVIDER=anthropic  -> ChatAnthropic       (Anthropic API, ANTHROPIC_API_KEY)
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import Settings, get_settings


class LLMConfigError(RuntimeError):
    """A required setting for the selected provider is missing."""


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Build the chat model for the configured provider.

    Imports are inside each branch so the unused provider's package is never
    loaded (and tests with a mocked model need neither AWS nor an API key).
    """
    settings = settings or get_settings()

    if settings.llm_provider == "bedrock":
        if not settings.bedrock_model_id:
            raise LLMConfigError(
                "LLM_PROVIDER=bedrock but BEDROCK_MODEL_ID is empty. "
                "Copy a model ID or inference profile ID from the Bedrock console into .env."
            )
        from langchain_aws import ChatBedrockConverse

        # boto3 resolves credentials itself: AWS_PROFILE (if set) -> env vars -> ~/.aws -> IAM role.
        return ChatBedrockConverse(
            model=settings.bedrock_model_id,
            region_name=settings.aws_region,
            credentials_profile_name=settings.aws_profile,
            max_tokens=settings.max_tokens,
        )

    if settings.llm_provider == "anthropic":
        if settings.anthropic_api_key is None:
            raise LLMConfigError(
                "LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is empty. "
                "Create a key in the Claude Console and put it in .env."
            )
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=settings.anthropic_model,
            api_key=settings.anthropic_api_key,
            max_tokens=settings.max_tokens,
        )

    # Unreachable: Settings validates llm_provider as a Literal.
    raise LLMConfigError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")
