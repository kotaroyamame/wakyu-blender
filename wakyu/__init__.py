"""共通和弓。入力は握りの弦側の面から矢筈までの引き尺、単位はmm。Blender内で使うときは0.001倍する。"""

from .profile import SIZES, Pose, Size, Wakyu, gauge, metrics

__all__ = ["SIZES", "Pose", "Size", "Wakyu", "gauge", "metrics"]
