"""Expose public selectors without reading credentials or local artifacts."""
from rags.model_catalog import catalog


def model_discovery(settings):
    profiles = [{"id": alias, "provider": profile.provider,
                 "enabled": settings.features.enabled("embedding." + profile.provider)}
                for alias, profile in sorted(settings.embedding_profiles.items())]
    return {"embeddings": catalog(settings.features)["embeddings"], "approved_profiles": profiles}


def tokenizer_discovery(settings):
    artifacts = [{"id": alias, "backend": item["backend"],
                  "enabled": settings.features.enabled("tokenizer." + item["backend"])}
                 for alias, item in sorted(settings.tokenizer_artifacts.items())]
    return {"tokenizers": catalog(settings.features)["tokenizers"], "registered_artifacts": artifacts}
