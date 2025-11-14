from roboflow import Roboflow

rf = Roboflow(api_key="bHaKbHPc036k1tKR9Bzc")
workspace = rf.workspace("recognitionhunonicdevice")
workspace.deploy_model(
    model_type="yolov11",  # Type of the model
    model_path="./train_v2",  # Path to model directory
    project_ids=["recognition_hunonic_device-3zc1i"],  # List of project IDs
    model_name="yolov11nv2",  # Name for the model (must have at least 1 letter, and accept numbers and dashes)
    filename="weights/best.pt"  # Path to weights file (default)
)