import sys
sys.path.append(r'c:\Users\estro\Desktop\noox-trainer')

import trainer_app


def test_modules_exist():
    import importlib
    assert importlib.util.find_spec('trainer_app.modes') is not None
    assert importlib.util.find_spec('trainer_app.mediapipe_processor') is not None
