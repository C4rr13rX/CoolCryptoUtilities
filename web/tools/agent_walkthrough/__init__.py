"""Agent-callable screenshot walkthrough video tools."""


def render_walkthrough(*args, **kwargs):
    from .render import render_walkthrough as render
    return render(*args, **kwargs)


def validate_manifest(*args, **kwargs):
    from .render import validate_manifest as validate
    return validate(*args, **kwargs)


__all__ = ["render_walkthrough", "validate_manifest"]
