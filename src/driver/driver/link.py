import queue
import socket
import threading
import time

TELLO_IP = '192.168.10.1'
CMD_PORT = 8889
CMD_REPLY_PORT = 9000

STATE_PORT = 8890

ALLOWED_WHEN_LOCKED = ('command', 'land', 'emergency', 'streamon', 'streamoff')
BLOCKED_REPLY = 'blocked: locked out (low battery)'

class TelloLink:
    def __init__(self, on_state=None, on_reply=None):
        self.addr = (TELLO_IP, CMD_PORT)
        self.on_state = on_state
        self.on_reply = on_reply
        self._cmd_lock = threading.Lock()
        self._replies = queue.Queue()
        self._running = True

        # setup 
        self.drone_ready = False


        # threads setup
        self.cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cmd_sock.bind(('', CMD_REPLY_PORT))
        self.cmd_sock.settimeout(1.0)
        self.state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.state_sock.bind(('', STATE_PORT))
        self.state_sock.settimeout(1.0)
        threading.Thread(target=self._reply_loop, daemon=True).start()
        threading.Thread(target=self._state_loop, daemon=True).start()


    def _blocked(self, cmd):
        return self.drone_ready and not (cmd in ALLOWED_WHEN_LOCKED or cmd.endswith('?'))


    def _reply_loop(self):
        while self._running:
            try:
                data, _ = self.cmd_sock.recvfrom(1024)
            except (socket.timeout, OSError):
                continue
            text = data.decode('utf-8', errors='ignore').strip()
            # if someones else is using cmd, just push the msg to queue
            if self._cmd_lock.locked() or self.on_reply is None:
                self._replies.put(text)
            else:
                self.on_reply(text)

    def _state_loop(self):
        while self._running:
            try:
                data, _ = self.state_sock.recvfrom(1024)
            except (socket.timeout, OSError):
                continue
            if self.on_state:
                self.on_state(data.decode('ascii', errors='ignore'), time.time())

    def send(self, cmd, timeout=3.0):
        with self._cmd_lock:
            try:
                self.cmd_sock.sendto(cmd.encode(), self.addr)
                return self._replies.get(timeout=timeout)
            except queue.Empty:
                return None

    
    def send_rc(self, a, b, c, d):
        if not self.drone_ready:
            return False
        self.cmd_sock.sendto(f'rc {a} {b} {c} {d}'.encode(), self.addr)
        return True

    def send_urgent(self, cmd):
        if self._blocked(cmd):
            return False
        self.cmd_sock.sendto(cmd.encode(), self.addr)
        self.last_cmd_time = time.time()
        return True

    def close(self):
        self._running = False
        self.cmd_sock.close()
        self.state_sock.close()
