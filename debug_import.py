import sys
try:
    import face_recognition_models
    print("face_recognition_models imported successfully")
    print("Path:", face_recognition_models.__file__)
except Exception as e:
    print(f"Failed to import face_recognition_models: {e}")
    import traceback
    traceback.print_exc()

try:
    import pkg_resources
    print("pkg_resources imported successfully")
except Exception as e:
    print(f"Failed to import pkg_resources: {e}")
