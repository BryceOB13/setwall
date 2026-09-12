"""ComfyUI node pack for Setwall: ordered reference packs from your own board.

Install: clone into ``ComfyUI/custom_nodes/`` (or from the registry), set
``SETWALL_URL`` / ``SETWALL_TOKEN`` or fill ``config.ini``, restart.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
