"""Setwall's outbound integrations — one package per host application.

Nothing here is imported by the server. Each subpackage is copied or symlinked
into the host tool (``comfyui`` goes into ComfyUI's ``custom_nodes/``) and
talks to Setwall over the REST facade in ``src/setwall/server.py``, on a token,
exactly as any third-party client would.
"""
