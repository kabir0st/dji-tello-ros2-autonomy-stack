import queue
import socket
import threading
import time

TELLO_IP = '192.168.10.1'
CMD_PORT = 8889
CMD_REPLY_PORT = 9000

STATE_PORT = 8890

ALLOWED_WHEN_LOCKED = ('command', 'land', 'emergency', 'stop', 'streamon', 'streamoff')
BLOCKED_REPLY = 'blocked: locked out (low battery)'
# what a waiting send() returns when stop/land/emergency cuts in: replies carry no id,
# so we can't tell its own reply from the urgent command's, and after a stop it is moot
INTERRUPTED_REPLY = 'interrupted by {}'

class TelloLink:
    def __init__(self, on_state=None, on_reply=None, on_send=None):
        self.addr = (TELLO_IP, CMD_PORT)
        self.on_state = on_state
        self.on_reply = on_reply
        # called with every command actually sent, for logging
        self.on_send = on_send
        self._cmd_lock = threading.Lock()
        self._replies = queue.Queue()
        self._running = True

        # setup
        self.ready = False        # SDK mode is on: rc is allowed
        self.locked_out = False   # low battery: only land/emergency/stop/queries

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
        return self.locked_out and not (cmd in ALLOWED_WHEN_LOCKED or cmd.endswith('?'))

    def _sendto(self, cmd):
        # only place where we send cmd to drone
        self.cmd_sock.sendto(cmd.encode(), self.addr)
        if self.on_send:
            self.on_send(cmd)

    def _reply_loop(self):
        while self._running:
            try:
                data, _ = self.cmd_sock.recvfrom(1024)
            except (socket.timeout, OSError):
                continue
            try:
                text = data.decode('ascii').strip()
            except UnicodeDecodeError:
                continue  # tello sometimes sends binary-protocol packets (0xcc ...); not an SDK reply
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
        if self._blocked(cmd):
            return BLOCKED_REPLY
        with self._cmd_lock:
            while True:
                try:
                    self._replies.get_nowait()
                except queue.Empty:
                    break
            try:
                self._sendto(cmd)
                return self._replies.get(timeout=timeout)
            except queue.Empty:
                return None

    
    def send_rc(self, a, b, c, d):
        if not self.ready:
            return False
        if self.locked_out and (a, b, c, d) != (0, 0, 0, 0):
            return False
        self._sendto(f'rc {a} {b} {c} {d}')
        return True

    def send_urgent(self, cmd):
        if self._blocked(cmd):
            return False
        word = cmd.split()[0] if cmd else ''
        self._sendto(cmd)
        # skips the lock, so wake any send() still waiting; if none is, the flush at the
        # start of the next send() drops this
        self._replies.put(INTERRUPTED_REPLY.format(word))
        return True

    def close(self):
        self._running = False
        self.cmd_sock.close()
        self.state_sock.close()
