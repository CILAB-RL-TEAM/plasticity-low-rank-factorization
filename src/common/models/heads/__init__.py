from src.common.models.heads.base import BaseHead
from src.common.models.heads.gap import GAPHead
from src.common.models.heads.mlp import MLPHead
from src.common.models.heads.linear import LinearHead

__all__ = [
    'BaseHead',
    'GAPHead',
    'MLPHead',
    'LinearHead'
]