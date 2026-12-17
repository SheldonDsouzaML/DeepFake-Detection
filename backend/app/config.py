from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "DeepTrace AI"
    max_upload_mb: int = 100
    max_video_seconds: int = 300
    video_sample_fps: float = 1.0
    video_max_frames: int = 120

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
