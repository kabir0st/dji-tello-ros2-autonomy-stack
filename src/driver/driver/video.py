import socket
import threading
import time

import av

VIDEO_PORT = 11111


class VideoReceiver:

    def __init__(self, on_frame):
        self.on_frame = on_frame
        self._running = True
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        self.sock.bind(('', VIDEO_PORT))
        # timeout so the loop re-checks _running; before streamon nothing arrives
        self.sock.settimeout(1.0)
        self.codec = av.CodecContext.create('h264', 'r')
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            try:
                data = self.sock.recv(2048)
            except (socket.timeout, OSError):
                continue
            stamp = time.time()   # arrival time, same clock as the state stamps
            try:
                packets = self.codec.parse(data)
            except av.error.FFmpegError:
                continue
            for packet in packets:
                try:
                    frames = self.codec.decode(packet)
                except av.error.FFmpegError:
                    continue
                for frame in frames:
                    # raw frame: the node converts it only if someone subscribes
                    self.on_frame(frame, stamp)

    def close(self):
        self._running = False
        self.sock.close()
        self._thread.join(timeout=2.0)
