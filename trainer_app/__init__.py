"""trainer_app package

This package contains modular trainer code and helpers for a GUI-based
training application (CNN, Transfer Learning, and MediaPipe keypoints CSV).
"""

# Do not import heavy submodules here (cv2, tensorflow, mediapipe) so that
# `import trainer_app` is lightweight and won't fail when those packages
# are not installed. Import submodules explicitly: e.g. `from trainer_app import modes`.
__all__ = ["modes", "mediapipe_processor", "data"]
