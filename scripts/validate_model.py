"""Validate the supported Flash-Next model, HTTP API and cleanup."""
if __package__:
    from .validate_flash_model import main
else:
    from validate_flash_model import main

if __name__ == "__main__":
    main()
