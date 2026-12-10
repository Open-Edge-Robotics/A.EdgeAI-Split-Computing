"""Import optional model dependencies only when selected."""


def robot_runtime(model, device="cpu"):
    if model.name == "resnet50":
        from .resnet50 import RobotResNet50
        return RobotResNet50(device)
    if model.name == "smolvla":
        from .smolvla import RobotSmolVLA
        return RobotSmolVLA(model, device)
    raise KeyError(model.name)


def edge_runtime(model, device="cpu"):
    if model.name == "resnet50":
        from .resnet50 import EdgeResNet50
        return EdgeResNet50(device)
    if model.name == "smolvla":
        from .smolvla import EdgeSmolVLA
        return EdgeSmolVLA(model, device)
    raise KeyError(model.name)
