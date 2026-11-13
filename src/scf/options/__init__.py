"""Import optional model dependencies only when selected."""


def robot_runtime(model, device="cpu"):
    if model.name == "smolvla":
        from .smolvla import RobotSmolVLA
        return RobotSmolVLA(model, device)
    raise KeyError(model.name)


def edge_runtime(model, device="cpu"):
    if model.name == "smolvla":
        from .smolvla import EdgeSmolVLA
        return EdgeSmolVLA(model, device)
    raise KeyError(model.name)
