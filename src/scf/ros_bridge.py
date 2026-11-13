"""ROS 2 result bridge on the robot.

The robot runtime (scf.robot --ros-udp 127.0.0.1:5320) sends every frame's result as one JSON datagram; this node
republishes it, so a robot's drive / arm stack subscribes to ROS 2 topics instead of the framework's socket:

  /scf/<robot>/result   std_msgs/String             the whole record (model, frame, option, latency, output)
  /scf/<robot>/class    std_msgs/Int32              ResNet-50 top-1 class
  /scf/<robot>/action   std_msgs/Float32MultiArray  SmolVLA action chunk (dims: steps x 7), normalized units

Kept out of the robot runtime so the runtime image needs no ROS: this runs in a ROS 2 Humble container on the same
host. Usage: python3 -m scf.ros_bridge [--port 5320]
"""
import argparse
import json
import socket


def main():
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float32MultiArray, Int32, MultiArrayDimension, String

    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=5320)
    a = p.parse_args()
    rclpy.init()
    node = Node("scf_result_bridge")
    pubs: dict[tuple[str, str], object] = {}

    def pub(robot, kind, typ):
        key = (robot, kind)
        if key not in pubs:
            pubs[key] = node.create_publisher(typ, f"/scf/{robot}/{kind}", 10)
        return pubs[key]

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", a.port))
    sock.settimeout(0.5)
    node.get_logger().info(f"listening on udp 127.0.0.1:{a.port}")
    n = 0
    while rclpy.ok():
        try:
            data, _ = sock.recvfrom(65535)
        except socket.timeout:
            continue
        rec = json.loads(data)
        robot = rec["robot"]
        pub(robot, "result", String).publish(String(data=data.decode()))
        if rec.get("top1") is not None:
            pub(robot, "class", Int32).publish(Int32(data=int(rec["top1"])))
        if rec.get("action"):
            steps, dims = rec["action_shape"]
            m = Float32MultiArray(data=[float(v) for v in rec["action"]])
            m.layout.dim = [MultiArrayDimension(label="steps", size=steps, stride=steps * dims),
                            MultiArrayDimension(label="dims", size=dims, stride=dims)]
            pub(robot, "action", Float32MultiArray).publish(m)
        n += 1
        if n % 100 == 1:
            node.get_logger().info(f"{n} results relayed (last: {robot} {rec['model']} frame {rec['frame']})")


if __name__ == "__main__":
    main()
