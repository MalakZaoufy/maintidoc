from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    qdrant_mode: str = "server"  # "server" ou "local"
    qdrant_url: str = "http://localhost:6333"
    qdrant_local_path: str = "qdrant_local"
    qdrant_collection: str = "maintidoc_text_v1"
    qdrant_image_collection: str = "maintidoc_images_v1"
    clip_image_model: str = "clip-ViT-B-32"
    clip_text_model: str = "sentence-transformers/clip-ViT-B-32-multilingual-v1"

    embedding_model: str = "BAAI/bge-m3"
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b-instruct"

    retrieval_top_k: int = 5
    score_threshold: float = 0.35
    api_base_url: str = "http://localhost:8000"

    @property
    def data_raw_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "raw"

    @property
    def data_processed_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "processed"
    
    @property
    def figures_dir(self) -> Path:
        return self.data_processed_dir / "figures"

    @property
    def manifest_path(self) -> Path:
        return PROJECT_ROOT / "data" / "manifest.csv"

    @property
    def users_path(self) -> Path:
        return PROJECT_ROOT / "config" / "users.json"

    @property
    def prompt_path(self) -> Path:
        return PROJECT_ROOT / "prompts" / "v1" / "rag_system.txt"

    @property
    def resolved_qdrant_local_path(self) -> Path:
        return PROJECT_ROOT / self.qdrant_local_path


settings = Settings()