import asyncio
import io
import unittest

from scf import wire


class WireTests(unittest.IsolatedAsyncioTestCase):
    async def test_timed_payload(self):
        reader = asyncio.StreamReader()
        data = b"\xff" * (2 * wire.TIMED_HEAD)
        encoded = wire.encode({"type": "infer", "frame": 5}, data)
        reader.feed_data(encoded)
        header, body, size, start, mid = await wire.read_timed(reader)
        self.assertEqual((header["frame"], body, size), (5, data, len(encoded)))
        self.assertGreaterEqual(mid, start)

    def test_blocking_reader_handles_fragmentation(self):
        class Socket(io.BytesIO):
            def recv(self, n):
                return self.read(min(n, 3))
        data = wire.encode({"type": "hello"}, b"abc")
        self.assertEqual(wire.receive(Socket(data)), ({"type": "hello"}, b"abc"))
        with self.assertRaises(EOFError):
            wire.receive(Socket(data[:-1]))
        with self.assertRaises(wire.WireError):
            wire.receive(Socket(b"XXXX" + data[4:]))
