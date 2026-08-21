from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    sarvam_api_key: str = ""
    supabase_url: str = ""
    supabase_service_key: str = ""
    ollama_model: str = "llama3.2:3b"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()
