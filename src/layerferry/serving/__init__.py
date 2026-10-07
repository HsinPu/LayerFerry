"""OpenAI-compatible HTTP serving for a single inference engine."""

def create_app(engine, config=None):
    """Import HTTP dependencies only when constructing an HTTP service."""
    from .api import create_app as factory

    return factory(engine, config)

__all__ = ["create_app"]
