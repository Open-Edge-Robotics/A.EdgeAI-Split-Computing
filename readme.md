A.EdgeAI-Split-Computing
========================

![System Architecture](docs/system_architecture.png)

A.EdgeAI-Split-Computing runs the first stages of a neural network on a robot and sends the intermediate feature map to an edge server for the remaining stages.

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

Run `python -m unittest discover -s tests -v` after installing the demo dependencies. The tests use randomly initialized weights and run offline.

Earlier robot demo
------------------
[![Video Label](http://img.youtube.com/vi/T0tR0FPEdmw/0.jpg)](https://youtu.be/T0tR0FPEdmw)
