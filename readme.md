# A.EdgeAI-Split-Computing

Multiple robots share one edge server. Each robot can run ResNet-50 locally, send RGB input or send an intermediate feature map. A PPO policy chooses a common execution option from the measured bandwidth, number of robots, queue and latency. The dashboard also supports manual control and an optional SmolVLA model.

## Run the multi-robot framework

Use Python 3.10 or newer from the repository root. The first run fetches torchvision's ImageNet ResNet-50 V2 weights if they are missing from the PyTorch cache.

```bash
python -m pip install -e ".[runtime]"
python -m scf.edge_server --split-only
```

Open [the dashboard](http://127.0.0.1:5301/) and start a robot in another terminal. Replace `image.jpg` with an image file or directory. The robot cycles through up to 16 images by default.

```bash
python -m scf.robot --robot r1 --data image.jpg --fps 5
```

Use a unique name for each robot. To add a virtual robot, generate a cache once and start replay in a third terminal. A virtual client waits for the profiled head duration and sends the actual cached packets. The edge still executes the tail.

```bash
python -m scf.robot --make-cache --data image.jpg --limit 1
python -m scf.robot --robot r2 --virtual --fps 5
```

By default, the server binds to loopback, with TCP port 5300 for SCF1 frames and HTTP port 5301 for the dashboard and API. For a trusted LAN, pass the edge machine's LAN IP to `--host` on both ends. The control interface has no authentication. Both sides default to CPU and accept `--device cuda`. Use `--duration 30` on the robot for a 30-second run or stop with Ctrl+C.

### Choose a policy

| Edge arguments | Behavior |
| --- | --- |
| No arguments | PPO chooses among 18 ResNet options, including local and raw RGB |
| `--split-only` | A second PPO policy chooses a cut and bit width among 16 feature transfers |
| `--control fixed --initial sp2_q4` | Keep stage 2 at 4 bits until a manual change |

Select **분할실행만 선택** in the dashboard to restrict PPO to feature transfers. Use **고정 선택지** to choose an exact option and press **적용**. The bandwidth input changes the policy's observation only. Choose **실측값** to resume measured values. The edge estimates throughput from transfers and periodic probes and evaluates PPO every 250 ms for ResNet-50 or every second for SmolVLA.

### Control and logs

```bash
curl http://127.0.0.1:5301/api/v1/status
curl -X POST -H 'Content-Type: application/json' -d '{"mode":"fixed","option":"sp3_q4"}' http://127.0.0.1:5301/api/v1/control
curl -X POST -H 'Content-Type: application/json' -d '{"mode":"ppo","split_only":true}' http://127.0.0.1:5301/api/v1/control
```

The edge writes requests, window metrics, applied decisions and PPO evaluations under `runs/<timestamp>/`. The robot writes frame timings and payload bytes under `runs/robots/`. Use `--out` to change the output directory. The dashboard provides log downloads. See [PPO training and profiling](docs/ppo.md) for the assumptions, hardware and commands used to generate the bundled actors.

### Optional SmolVLA and ROS 2

Install the VLA dependencies and enable both models on both endpoints to switch from the dashboard. The model uses `HuggingFaceVLA/smolvla_libero`. Supply your own preprocessed observations as a NumPy archive in the format below.

```bash
python -m pip install -e ".[runtime,vla]"
python -m scf.edge_server --models resnet50,smolvla
# In a second terminal
python -m scf.robot --models resnet50,smolvla --robot r1 --data image.jpg --frames observations.npz
```

The archive contains `images` (uint8, N × 2 × 256 × 256 × 3), `state` (float32, N × 8), `tokens` (integer, N × padded length) and `n_lang` (integer, N valid lengths). Use the model's preprocessed states and token IDs. SmolVLA can send raw observations, vision features, FP32 or 4-bit prefix embeddings, or the KV cache. The resulting 50 × 7 action chunk is in normalized model units. The nominal 1 Hz request rate can exceed CPU throughput.

In a ROS 2 environment with `rclpy` and `std_msgs`, run `python -m scf.ros_bridge` and pass `--ros-udp 127.0.0.1:5320` to the robot. It publishes results on `/scf/<robot>/result`, `/scf/<robot>/class` and `/scf/<robot>/action` as applicable.

## Verify the installation

```bash
# Offline tests with randomly initialized ResNet-50 weights
python -m unittest discover -s tests -v
# Loopback test using pretrained weights, one image-processing client and one replay client
python tests/live_cluster.py image.jpg
```

The following standalone example uses a separate HTTP endpoint and the same feature codec as the multi-robot runtime.

Quantized ResNet-50
-------------------

The [example](examples/quantized_resnet50.py) uses torchvision's ImageNet ResNet-50 V2 weights and a single 224 × 224 RGB input. It runs on CPU by default. The first run downloads the weights if they are missing from the PyTorch cache.

From the repository root, use Python 3.10 or newer and replace `image.jpg` with a local image.

```bash
python -m pip install -e ".[demo]"
python examples/quantized_resnet50.py --split 2 infer image.jpg --bits 4
```

This runs the head and tail locally with the same serialized packet used over HTTP. To test two processes, start the edge server in one terminal and run the client in another.

```bash
# Edge
python examples/quantized_resnet50.py --split 2 serve

# Robot
python examples/quantized_resnet50.py --split 2 infer image.jpg --edge http://127.0.0.1:8000
```

Use the same `--split` on both sides. Values 1–4 select the output of `layer1` through `layer4`. For separate devices on a trusted network, set `serve --host` to the edge machine's LAN address and use that address in `--edge`. The demo endpoint is `POST /infer` with an `application/octet-stream` body. The response includes the predicted class ID and label.

### Feature map format

The [NumPy codec](src/scf/quantization.py) accepts floating-point arrays in NCHW order. It computes a minimum and maximum for each channel of each sample and rounds values to evenly spaced levels. The default is 4 bits. The encoder packs two 4-bit or four 2-bit codes into each byte. Set `--bits 32` to transfer FP32 values directly.

| Split | Feature shape | FP32 bytes | 8-bit bytes | 4-bit bytes | 2-bit bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| SP2 | 1 × 512 × 28 × 28 | 1,605,656 | 405,528 | 204,824 | 104,472 |
| SP3 | 1 × 1024 × 14 × 14 | 802,840 | 208,920 | 108,568 | 58,392 |

Sizes include the 24-byte packet header and, for quantized packets, the channel ranges. HTTP overhead is excluded. For comparison, the uncompressed RGB input takes 150,528 bytes. Quantization can change the prediction.
