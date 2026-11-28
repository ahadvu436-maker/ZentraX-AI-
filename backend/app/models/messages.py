"""Compatibility shim re-exporting Message and SenderType from app.models.message."""
from app.models.message import Message, SenderType

__all__ = ["Message", "SenderType"]
